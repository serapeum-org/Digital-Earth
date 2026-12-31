"""`points(size=...)`: a column stretched into pixels, or a radius on the ground."""

import json

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
gpd = pytest.importorskip("geopandas")

from bokeh.models import HoverTool, Legend  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth.base.ground import GroundEllipse, GroundRectangle
from digitalearth.base.spec import Encoding  # noqa: E402
from digitalearth.interactive import (  # noqa: E402
    GroundRadius,
    InteractiveMap,
    SizeBy,
)
from digitalearth.interactive.builders.sizes import (  # noqa: E402
    PIXELS,
    ground_circles,
    sized_frame,
)


def _keys(figure) -> list:
    """The keys of marker sizes in a figure."""
    return [
        legend
        for legend in figure.select({"type": Legend})
        if str(legend.name).startswith("size-key")
    ]


def _width(item) -> float:
    """How wide the marker of one entry is drawn."""
    (marker,) = item.renderers[0].glyph.defs.values()
    return marker.args["radius"] * 2


@pytest.fixture
def towns():
    """Three points near 60 degrees north with a number and a radius each, one radius missing."""
    return FeatureCollection(
        gpd.GeoDataFrame(
            {
                "pop": [1.0, 50.0, 100.0],
                "kind": ["a", "b", "a"],
                "metres": [500.0, np.nan, 2000.0],
            },
            geometry=gpd.points_from_xy([10, 11, 12], [59.5, 60.5, 60]),
            crs=4326,
        )
    )


def _figure(interactive_map):
    """Return the Bokeh figure the map draws."""
    return hv.render(interactive_map.render())


class TestSizeBy:
    """A column becomes a marker size."""

    @pytest.mark.parametrize("size", ["pop", SizeBy("pop")])
    def test_the_column_is_stretched_into_the_pixels(self, towns, size):
        """The lowest value is the smallest marker; a column name alone means the same."""
        figure = _figure(InteractiveMap().points(towns, size=size))
        drawn = figure.renderers[0].data_source.data
        assert list(drawn["size"]) == pytest.approx([4, 4 + 20 * 49 / 99, 24])

    def test_it_joins_a_colour_and_stays_out_of_the_tooltip(self, towns):
        """Two channels, two columns; the pixels are ours, not the reader's."""
        m = InteractiveMap().points(towns, column="pop", size=SizeBy("metres"))
        (hover,) = _figure(m).select({"type": HoverTool})
        shown = [label for label, _ in hover.tooltips]
        assert {"pop", "metres"} <= set(shown)
        assert PIXELS not in shown

    def test_a_classified_colour_works_beside_it(self, towns):
        """The categorical path relabels the frame first."""
        m = InteractiveMap().points(
            towns, column="kind", scheme="categorical", size=SizeBy("pop")
        )
        assert len(_figure(m).renderers[0].data_source.data["size"]) == 3

    @pytest.mark.parametrize("legend, keys", [(True, 1), (False, 0)])
    def test_the_key_can_be_left_out(self, towns, legend, keys):
        """It is drawn once, titled with the column."""
        m = InteractiveMap().points(towns, size=SizeBy("pop", legend=legend))
        assert [key.title for key in _keys(_figure(m))] == ["pop"] * keys

    def test_the_key_says_which_size_means_which_value(self, towns):
        """From the largest marker down to the smallest, in a list beside the map."""
        m = InteractiveMap().points(towns, size=SizeBy("pop", pixels=(6, 30)))
        figure = _figure(m)
        (key,) = _keys(figure)
        assert key in figure.right
        assert [item.label.value for item in key.items] == [
            "100",
            "75.2",
            "50.5",
            "25.8",
            "1",
        ]
        assert [_width(item) for item in key.items] == [30, 24, 18, 12, 6]
        assert min(key.glyph_width, key.glyph_height) >= 30

    def test_the_numbers_are_text_of_the_page(self, towns):
        """Bokeh's own bar of sizes loses its numbers as soon as the map has a basemap, so it is not used."""
        m = InteractiveMap().basemap().points(towns, size="pop")
        page = m.to_html()
        assert "SizeBar" not in page
        assert '"value":"100"' in page

    def test_a_large_number_is_written_out(self, towns):
        """Three digits are enough to tell the sizes apart, and none is written as a power of ten."""
        towns["pop"] = towns["pop"] * 12_345
        (key,) = _keys(_figure(InteractiveMap().points(towns, size="pop")))
        assert key.items[0].label.value == "1230000"

    def test_values_close_together_have_numbers_of_their_own(self, towns):
        """Three digits do not tell one year from the next."""
        towns["year"] = [1990, 2010, 2024]
        (key,) = _keys(_figure(InteractiveMap().points(towns, size="year")))
        written = [item.label.value for item in key.items]
        assert len(set(written)) == 5
        assert (written[0], written[-1]) == ("2024", "1990")

    def test_two_layers_that_say_the_same_share_one_key(self, towns):
        """The column, its range and the pixels are the same."""
        m = InteractiveMap().points(towns, size="pop").points(towns, size="pop")
        assert len(_keys(_figure(m))) == 1

    def test_a_key_and_a_legend_of_categories_stay_apart(self, towns):
        """The engine adds the categories to the first legend it finds, whichever layer came first."""
        squares = towns.set_geometry(towns.to_crs(3857).buffer(5e4).to_crs(4326))
        for first in ("points", "choropleth"):
            m = InteractiveMap()
            layers = {
                "points": lambda: m.points(towns, size="pop"),
                "choropleth": lambda: m.choropleth(
                    squares, "kind", scheme="categorical", show_legend=True
                ),
            }
            layers.pop(first)()
            next(iter(layers.values()))()
            figure = _figure(m)
            (key,) = _keys(figure)
            assert len(key.items) == 5
            others = [legend for legend in figure.legend if legend is not key]
            assert all(len(legend.items) < 5 for legend in others)

    def test_a_figure_that_is_drawn_anew_keeps_its_key(self, towns, dataset):
        """A layer that follows the view makes the engine go over the legends each time."""
        m = InteractiveMap().rasterize(towns).points(towns, size="pop")
        plot = hv.renderer("bokeh").get_plot(m.render())
        plot.refresh()
        (key,) = _keys(plot.state)
        assert len(key.items) == 5

    def test_a_hidden_layer_has_no_key(self, towns):
        """There is no marker on the map for it to explain."""
        m = InteractiveMap().points(towns, size="pop", visible=False)
        assert _keys(_figure(m)) == []

    def test_a_scale_bar_and_a_key_share_the_map(self, towns):
        """Both are drawn on the whole figure."""
        from bokeh.models import ScaleBar

        figure = _figure(InteractiveMap().points(towns, size="pop").scale_bar())
        assert len(_keys(figure)) == len(list(figure.select({"type": ScaleBar}))) == 1

    def test_two_ranges_get_two_keys(self, towns):
        """The same column name in another table does not mean the same sizes."""
        larger = towns.copy()
        larger["pop"] = larger["pop"] * 1000
        m = InteractiveMap().points(towns, size="pop").points(larger, size="pop")
        assert len(_keys(_figure(m))) == 2

    def test_the_callers_tooltip_wins(self, towns):
        """As any other option written in the call does."""
        m = InteractiveMap().points(towns, size="pop", hover_tooltips=["kind"])
        (hover,) = _figure(m).select({"type": HoverTool})
        assert [label for label, _ in hover.tooltips] == ["kind"]

    def test_one_column_may_drive_both_channels(self, towns):
        """A gap in it is a missing category and a missing marker, not an error."""
        m = InteractiveMap().points(
            towns, column="metres", scheme="categorical", size="metres"
        )
        assert _figure(m).renderers

    def test_the_key_leaves_the_callers_hook_alone(self, towns):
        """And drawing again adds no second key."""
        ran = []
        m = InteractiveMap().points(
            towns, size="pop", hooks=[lambda plot, element: ran.append(1)]
        )
        plot = hv.renderer("bokeh").get_plot(m.render())
        for hook in plot.hooks:
            hook(plot, None)
        assert ran
        assert len(_keys(plot.state)) == 1

    def test_the_description_names_the_column_and_comes_back(self, towns):
        """What other tiers read is a size channel bound to a field, with its limits and pixels."""
        m = InteractiveMap().points(towns, size=SizeBy("pop", pixels=(6, 30)))
        stored = json.loads(json.dumps(m.figure_spec.layers.to_dict()))
        (layer,) = type(m.figure_spec.layers).from_dict(stored)
        size = layer.symbology.encodings["size"]
        assert (size.field, size.output_range) == ("pop", (6.0, 30.0))
        assert (size.scale.vmin, size.scale.vmax) == (1.0, 100.0)

    def test_an_encoding_without_limits_takes_them_from_the_data(self, towns):
        """As one from another tier may be."""
        frame, encoding = sized_frame(towns, Encoding.by_field("size", "pop"))
        assert frame[PIXELS].tolist()[0] == 4.0
        assert encoding.scale.vmax == 100.0
        assert PIXELS not in towns.columns

    def test_a_column_with_one_value_gets_the_smallest_marker(self):
        """There is nothing to stretch."""
        assert SizeBy("v").encoding([7.0, 7.0]).resolve([7.0]) == [4.0]

    def test_what_cannot_size_a_marker_is_refused(self):
        """With a message that says what is wrong."""
        with pytest.raises(ValueError, match="column name"):
            SizeBy("")
        with pytest.raises(ValueError, match="smallest, largest"):
            SizeBy("v", pixels=(9, 3))
        by_value = SizeBy("v")
        with pytest.raises(ValueError, match="no number"):
            by_value.encoding([np.nan])


class TestGroundRadius:
    """A point becomes a circle of that radius on the ground."""

    @pytest.mark.parametrize("latitude", [0.0, 60.0])
    def test_the_circle_has_that_radius_on_the_ground(self, latitude):
        """Web Mercator draws it twice as wide at 60 degrees north."""
        (ring,) = ground_circles(
            np.array([10.0]), np.array([latitude]), np.array([1000.0]), 3857
        )
        width = np.ptp(ring[:, 0]) * np.cos(np.radians(latitude))
        assert width == pytest.approx(2000, rel=0.005)

    @pytest.mark.parametrize("crs, width", [(3857, 100_000), (4326, 0.8983)])
    def test_a_circle_over_the_180th_meridian_stays_in_one_piece(self, crs, width):
        """Its two halves are not a world apart."""
        (ring,) = ground_circles(
            np.array([179.99]), np.array([0.0]), np.array([50_000.0]), crs
        )
        assert np.ptp(ring[:, 0]) == pytest.approx(width, rel=0.01)

    @pytest.mark.parametrize(
        "asked, drawn", [({}, 0.5), ({"opacity": 0.1}, 0.1), ({"fill_alpha": 0.9}, 0.9)]
    )
    def test_the_opacity_reaches_the_fill(self, towns, asked, drawn):
        """Half see-through unless the caller says otherwise."""
        m = InteractiveMap().points(towns, size=GroundRadius(500), **asked)
        assert _figure(m).renderers[0].glyph.fill_alpha == drawn

    def test_a_map_in_another_crs_draws_them_too(self, towns):
        """The figure's axis counts in the units of that CRS."""
        m = InteractiveMap(crs=32632).points(towns, size=GroundRadius(1000))
        assert len(m.layers[0]) == 3
        west, _ = m.layers[0].range(0)
        assert _figure(m).x_range.start == pytest.approx(west, rel=0.05)

    def test_too_many_circles_are_refused_with_a_reason(self, towns, monkeypatch):
        """The limit every polygon layer has."""
        monkeypatch.setattr("digitalearth.base.bigdata.POLYGON_VERTEX_BUDGET", 100)
        m, radius = InteractiveMap(), GroundRadius(1000)
        with pytest.raises(ValueError, match="vertices"):
            m.points(towns, size=radius)

    def test_one_radius_draws_every_point(self, towns):
        """As polygons carrying the points' own columns."""
        m = InteractiveMap().points(towns, size=GroundRadius(1000), column="pop")
        layer = m.layers[0]
        assert type(layer).__name__ == "Polygons"
        assert len(layer) == 3
        assert [d.name for d in layer.vdims] == ["pop", "kind", "metres"]

    def test_a_column_gives_each_its_own_and_the_largest_comes_first(self, towns):
        """The one with no radius is left out."""
        m = InteractiveMap().points(towns, size=GroundRadius("metres"))
        bounds = m.layers[0].data.geometry.bounds
        widths = (bounds.maxx - bounds.minx).tolist()
        assert len(widths) == 2
        assert widths[0] / widths[1] == pytest.approx(4, rel=0.05)
        assert _figure(m).renderers

    def test_a_category_colours_the_circles(self, towns):
        """The same relabelling as for markers."""
        m = InteractiveMap().points(
            towns, size=GroundRadius(500), column="kind", scheme="categorical"
        )
        assert _figure(m).renderers

    def test_the_radius_is_part_of_the_figure(self, towns):
        """So the layer can be drawn from its description."""
        m = InteractiveMap().points(towns, size=GroundRadius("metres"))
        (layer,) = m.figure_spec.layers
        assert layer.symbology.props["radius"] == "metres"
        again = m._renderer.draw_layer(m.figure_spec, layer.id).element
        assert len(again) == 2

    @pytest.mark.parametrize("wrong", [0, -5, np.nan, "", True])
    def test_a_radius_that_is_none_is_refused(self, wrong):
        """Zero, negative, missing, empty and a boolean."""
        with pytest.raises(ValueError, match="positive number of metres"):
            GroundRadius(wrong)

    def test_a_column_without_one_radius_is_refused(self, towns):
        """Rather than drawn as an empty layer."""
        towns["metres"] = -1.0
        m, radius = InteractiveMap(), GroundRadius("metres")
        with pytest.raises(ValueError, match="no point has a positive radius"):
            m.points(towns, size=radius)

    @pytest.mark.parametrize(
        "size", [GroundEllipse(1000, 500), GroundRectangle(1000, 500)], ids=str
    )
    def test_the_shapes_it_does_not_draw_are_refused(self, towns, size):
        """At the call, and in a figure the static map described."""
        from digitalearth import Map, to_backend

        m = InteractiveMap()
        with pytest.raises(ValueError, match="takes a GroundRadius"):
            m.points(towns, size=size)
        with Map(crs=3857) as static:
            figure = static.points(towns, size=size).figure_spec
            with pytest.raises(ValueError, match="takes a GroundRadius"):
                to_backend(figure, "interactive")

    def test_the_static_map_draws_the_same_circles(self, towns):
        """Not markers, which is what a recipe it does not know becomes."""
        from matplotlib.collections import PolyCollection

        from digitalearth import to_backend

        m = InteractiveMap().points(towns, size=GroundRadius(1000), name="towns")
        with to_backend(m.figure_spec, "matplotlib") as static:
            circles = static.artist("towns")
            assert isinstance(circles, PolyCollection)
            assert len(circles.get_paths()) == 3

    def test_it_draws_the_circles_of_a_static_figure(self, towns):
        """The two tiers describe a radius alike."""
        from digitalearth import Map, to_backend

        with Map(crs=3857) as static:
            figure = static.points(towns, size=GroundRadius(1000)).figure_spec
            assert len(to_backend(figure, "interactive").layers[0]) == 3
