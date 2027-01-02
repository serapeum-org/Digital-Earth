"""What is in the picture a map is saved as, read from its pixels.

The style of a layer passes through two engines on its way into an image, and what is set on a layer is not always what
is drawn. So these save the map and look at the colours in the file.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection
from shapely.geometry import box

from digitalearth.interactive import GroundRadius, InteractiveMap

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture
def saved(tmp_path):
    """Save a map as an image and return its pixels, as red, green and blue between 0 and 1."""
    from matplotlib.image import imread

    def save(m) -> np.ndarray:
        out = tmp_path / "map.png"
        m.save(out)
        return imread(out)[..., :3]

    return save


def _share(pixels, colour, opacity=1.0, tolerance=0.03) -> float:
    """The share of the picture in one colour, seen through to the white page at an opacity below one."""
    seen = opacity * np.array(to_rgb(colour)) + (1 - opacity)
    return float((np.abs(pixels - seen).max(axis=-1) < tolerance).mean())


def _coloured(pixels) -> float:
    """The share of the picture that is not grey, black or white."""
    return float((np.ptp(pixels, axis=-1) > 0.1).mean())


@pytest.fixture(scope="module")
def world():
    """A raster of the whole world whose values grow from west to east."""
    ramp = np.tile(np.linspace(0, 1, 72, dtype="float32"), (36, 1))
    place = GeoReference(geo=(-180, 5, 0, 90, 0, -5), epsg=4326)
    return Dataset.from_array(ramp, geo_ref=place, no_data_value=-9999)


@pytest.fixture(scope="module")
def blocks():
    """Four large squares in a row, with a number, a kind and a text each."""
    return gpd.GeoDataFrame(
        {"n": [0.0, 1.0, 2.0, 3.0], "kind": ["a", "b", "c", "d"]},
        geometry=[box(10 * i, 0, 10 * i + 8, 20) for i in range(4)],
        crs=4326,
    )


@pytest.fixture(scope="module")
def dots():
    """Three points far apart, with a number each."""
    return gpd.GeoDataFrame(
        {"n": [0.0, 1.0, 2.0]},
        geometry=gpd.points_from_xy([0, 20, 40], [0, 15, 5]),
        crs=4326,
    )


PLACES = pytest.mark.parametrize("projection", [None, "Robinson", "PlateCarree"])


class TestRasters:
    """The cells are there, in the colours of their values."""

    @pytest.mark.parametrize("projection", ["Robinson", "Mollweide", "PlateCarree"])
    @pytest.mark.parametrize("kind", ["field", "quadmesh"])
    def test_a_raster_of_the_whole_world_is_seen(self, saved, world, kind, projection):
        """The cells at the edge of the world used to be stretched over all of it, in white."""
        m = getattr(InteractiveMap(crs=4326), kind)(world, cmap="viridis")
        assert _coloured(saved(m.projection(projection))) > 0.3

    def test_a_see_through_raster_of_the_world_is_seen_too(self, saved, world):
        """Half as strong as the colormap."""
        m = InteractiveMap(crs=4326).field(world, cmap="autumn", opacity=0.5)
        pixels = saved(m.projection("Robinson"))
        assert _coloured(pixels) > 0.3
        assert _share(pixels, "red", 0.5, 0.05) > 0.001

    @pytest.mark.parametrize("projection_first", [False, True])
    @pytest.mark.parametrize("kind", ["field", "quadmesh", "rgb"])
    def test_a_layer_on_top_does_not_cut_the_raster(
        self, world, dots, kind, projection_first
    ):
        """The map reaches as far as the raster does."""
        m = InteractiveMap(crs=4326)
        if projection_first:
            m.projection("PlateCarree")
        if kind == "rgb":
            bands = np.random.default_rng(1).random((3, 36, 72)).astype("float32")
            place = GeoReference(geo=(-180, 5, 0, 90, 0, -5), epsg=4326)
            m.rgb(Dataset.from_array(bands, geo_ref=place), bands=[1, 2, 3])
        else:
            getattr(m, kind)(world)
        m.points(dots).projection("PlateCarree")
        axes = hv.render(m.render(), backend="matplotlib").axes[0]
        assert axes.get_xlim() == pytest.approx((-180, 180), abs=1)


class TestAreas:
    """An area has the fill and the outline that were asked for, whatever columns its table has."""

    @PLACES
    @pytest.mark.parametrize("bare", [False, True], ids=["columns", "bare"])
    def test_a_flat_colour_is_drawn(self, saved, blocks, bare, projection):
        """HoloViews would colour an area by the first column it finds."""
        shapes = blocks[["geometry"]] if bare else blocks
        m = InteractiveMap(crs=4326).polygons(shapes, color="red", fill_alpha=0.5)
        pixels = saved(m.projection(projection))
        assert _share(pixels, "red", 0.5) > 0.2
        assert _coloured(pixels) - _share(pixels, "red", 0.5) < 0.05
        assert _share(pixels, "black", tolerance=0.3) > 0.005

    @PLACES
    def test_an_outline_alone_has_no_fill(self, saved, blocks, projection):
        """What `polygons()` draws without a column."""
        m = InteractiveMap(crs=4326).polygons(blocks, line_color="firebrick")
        pixels = saved(m.projection(projection))
        assert 0.001 < _coloured(pixels) < 0.1
        assert _share(pixels, "firebrick", tolerance=0.2) > 0.001

    def test_a_faint_fill_leaves_the_outline_strong(self, saved, blocks):
        """The way to draw areas over something that has to stay visible."""
        m = InteractiveMap(crs=4326).polygons(
            blocks, color="blue", line_color="firebrick", line_width=3, fill_alpha=0.1
        )
        pixels = saved(m)
        assert _share(pixels, "blue", 0.1) > 0.2
        assert _share(pixels, "firebrick", tolerance=0.1) > 0.005

    @pytest.mark.parametrize("fill", ["transparent", "no such colour"])
    def test_a_fill_that_is_no_colour_leaves_the_outline(self, saved, blocks, fill):
        """Bokeh knows a colour that is none, and matplotlib knows neither of these."""
        m = InteractiveMap(crs=4326).polygons(
            blocks, fill_color=fill, line_color="firebrick", line_width=3
        )
        pixels = saved(m)
        assert _share(pixels, "firebrick", tolerance=0.1) > 0.005
        assert _coloured(pixels) < 0.1

    @PLACES
    def test_circles_on_the_ground_have_their_colour(self, saved, dots, projection):
        """They are areas too, half see-through unless the caller says otherwise."""
        m = InteractiveMap().points(dots, size=GroundRadius(4e5), color="red")
        assert _share(saved(m.projection(projection)), "red", 0.5) > 0.01

    @pytest.mark.parametrize("cmap", ["tab10", "Category10"])
    def test_categories_keep_their_colours_behind_a_faint_fill(
        self, saved, blocks, cmap
    ):
        """The first four colours of the list, under the name either engine has for it."""
        m = InteractiveMap(crs=4326).choropleth(
            blocks, "kind", cmap=cmap, fill_alpha=0.6
        )
        pixels = saved(m)
        for colour in ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"):
            assert _share(pixels, colour, 0.6) > 0.05

    def test_values_keep_their_colours_without_an_outline(self, saved, blocks):
        """From the first colour of the colormap to the last, which Bokeh names in capitals."""
        m = InteractiveMap(crs=4326).choropleth(
            blocks, "n", cmap="Viridis", line_alpha=0
        )
        pixels = saved(m)
        assert _share(pixels, "#440154") > 0.05
        assert _share(pixels, "#fde725") > 0.05
        assert _share(pixels, "black", tolerance=0.02) < 0.03

    def test_a_hidden_layer_is_not_in_the_picture(self, saved, blocks, dots):
        """matplotlib's areas have no switch of their own."""
        m = InteractiveMap(crs=4326).points(dots, color="black")
        m.choropleth(blocks, "n", visible=False)
        pixels = saved(m)[:, :120]  # without the colour bar
        assert _coloured(pixels) < 0.01


class TestMarkers:
    """A marker has a fill and a ring."""

    @PLACES
    def test_a_hollow_marker_keeps_the_colour_of_its_value(
        self, saved, dots, projection
    ):
        """The ring is all there is to see of it."""
        m = InteractiveMap(crs=4326).points(
            dots, column="n", cmap="cool", colorbar=False, fill_alpha=0, size=40
        )
        assert _coloured(saved(m.projection(projection))) > 0.001

    def test_a_faint_marker_keeps_a_strong_ring(self, saved, dots):
        """As on the live map."""
        m = InteractiveMap(crs=4326).points(
            dots, color="red", fill_alpha=0.2, size=60, line_width=6
        )
        pixels = saved(m)
        assert _share(pixels, "red", 0.2) > 0.001
        assert _share(pixels, "red") > 0.001


class TestTheWholePicture:
    """What stands around the layers."""

    @pytest.mark.parametrize("projection", [None, "PlateCarree", "Mercator", 4326])
    @pytest.mark.parametrize("kind", ["choropleth", "field"])
    def test_a_map_with_a_colour_bar_is_not_cropped_to_the_bar(
        self, saved, blocks, world, kind, projection
    ):
        """Where the degrees are written at the edge of the map, its box had no size."""
        m = InteractiveMap(crs=4326 if kind == "field" else 3857, title="Map")
        m.choropleth(blocks, "n") if kind == "choropleth" else m.field(world)
        height, width, _ = saved(m.projection(projection)).shape
        assert width > 200
        assert height > 80

    @pytest.fixture(params=["world", "patch"])
    def raster(self, request, world):
        """The whole world, and a patch of half a degree: the two sizes the crop was seen on (#936)."""
        if request.param == "world":
            return world
        values = np.linspace(-40, 40, 2500, dtype="float32").reshape(50, 50)
        place = GeoReference(geo=(8, 0.01, 0, 50, 0, -0.01), epsg=4326)
        return Dataset.from_array(values, geo_ref=place, no_data_value=-999)

    def test_a_graticule_does_not_crop_the_map_to_the_colour_bar(self, saved, raster):
        """Under a graticule the titles at the sides had no place, so the image kept the bar alone (#936)."""
        m = InteractiveMap(crs=4326).field(raster, cmap="RdBu_r").graticule()
        pixels = saved(m)
        assert pixels.shape[1] > 200
        assert _coloured(pixels) > 0.25

    @pytest.mark.parametrize("projection", [None, "PlateCarree", "Robinson"])
    def test_a_class_raster_keeps_the_title_of_the_map(self, world, projection):
        """The stack of classes is drawn as one image, which takes its style over."""
        from digitalearth.interactive.render.matplotlib_style import drawn_by_matplotlib

        m = InteractiveMap(crs=4326, title="Land").class_raster(_shares(), [1, 2])
        drawn = m.projection(projection).render()
        if projection is None:
            drawn = drawn_by_matplotlib(drawn)
        assert hv.render(drawn, backend="matplotlib").axes[0].get_title() == "Land"

    @pytest.mark.parametrize("first", ["classes", "points"])
    @pytest.mark.parametrize("projection", [None, "PlateCarree"])
    def test_one_legend_names_classes_and_categories(
        self, blocks, dots, first, projection
    ):
        """Whichever was added first, and as on the live map."""
        from matplotlib.legend import Legend

        from digitalearth.interactive.render.matplotlib_style import drawn_by_matplotlib

        m = InteractiveMap(crs=4326)
        kinds = dots.assign(kind=["a", "b", "a"])
        layers = [
            lambda: m.class_raster(_shares(), [1, 2], class_names=["wood", "water"]),
            lambda: m.points(kinds, column="kind", scheme="categorical"),
        ]
        for draw in layers if first == "classes" else layers[::-1]:
            draw()
        drawn = m.projection(projection).render()
        if projection is None:
            drawn = drawn_by_matplotlib(drawn)
        figure = hv.render(drawn, backend="matplotlib")
        (legend,) = figure.findobj(Legend)
        names = {text.get_text() for text in legend.get_texts()}
        assert names == {"a", "b", "wood", "water"}

    @pytest.mark.parametrize("projection", [None, "PlateCarree"])
    def test_a_hidden_class_raster_is_not_named(self, dots, projection):
        """There is nothing on the map for the names to explain."""
        from matplotlib.legend import Legend

        from digitalearth.interactive.render.matplotlib_style import drawn_by_matplotlib

        m = InteractiveMap(crs=4326).points(dots)
        m.class_raster(_shares(), [1, 2], visible=False)
        drawn = m.projection(projection).render()
        if projection is None:
            drawn = drawn_by_matplotlib(drawn)
        assert not hv.render(drawn, backend="matplotlib").findobj(Legend)

    def test_a_layer_that_draws_itself_anew_is_saved(self, saved, blocks):
        """An image has the first of its frames, without a browser to photograph it."""
        m = InteractiveMap(crs=4326).polygons(
            blocks, color="red", fill_alpha=1, resample=True
        )
        assert _share(saved(m), "red") > 0.2


def _shares():
    """The shares of two classes over the whole world."""
    ramp = np.tile(np.linspace(0, 1, 72, dtype="float32"), (36, 1))
    place = GeoReference(geo=(-180, 5, 0, 90, 0, -5), epsg=4326)
    return Dataset.from_array(
        np.stack([ramp, 1 - ramp]), geo_ref=place, no_data_value=-1
    )


class TestColumnsWithTheNameOfAnAxis:
    """Coordinates are read from the geometry, whatever else the table holds."""

    @pytest.mark.parametrize("epsg", [4326, 3035, 3857])
    @pytest.mark.parametrize(
        "names", [("x", "y"), ("y",), ("Longitude", "Latitude")], ids="-".join
    )
    @pytest.mark.parametrize("kind", ["points", "polygons", "rasterize", "ground"])
    def test_a_layer_is_drawn_where_its_geometry_is(self, blocks, epsg, names, kind):
        """The numbers in the table are far away from the shapes."""
        table = blocks.assign(**dict.fromkeys(names, 1e6 * np.arange(4.0)))
        if kind != "polygons":
            table = table.set_geometry(table.to_crs(3857).centroid.to_crs(4326))
        m = InteractiveMap(crs=epsg)
        draw = {
            "points": lambda: m.points(table, column=names[0]),
            "polygons": lambda: m.polygons(table),
            "rasterize": lambda: m.rasterize(table, dynamic=False),
            "ground": lambda: m.points(table, size=GroundRadius(1e5)),
        }
        draw[kind]()
        west, _, east, _ = table.to_crs(epsg).total_bounds
        axis = hv.render(m.render()).x_range
        reach = 0.3 * (east - west)
        assert west - reach < axis.start < axis.end < east + reach


class TestSimplifiedLinesOfSeveralParts:
    """`lines(resample=True)` for the table pyramids hands out, which splits its parts in a way of its own."""

    def test_outlines_in_another_crs_are_drawn(self):
        """The states of Germany, read in degrees and drawn in Web Mercator."""
        states = FeatureCollection.read_file("examples/data/germany_adm1.geojson")
        outlines = states.set_geometry(states.boundary).assign(n=range(16))
        m = InteractiveMap().lines(outlines, column="n", resample=True)
        (renderer,) = hv.render(m.render()).renderers
        assert set(renderer.data_source.data["n"]) == set(range(16))

    def test_rows_that_share_an_index_keep_their_own_values(self):
        """A table put together from two has its index twice."""
        states = gpd.read_file("examples/data/germany_adm1.geojson").to_crs(3857)
        outlines = states.set_geometry(states.boundary).assign(n=range(16))
        twice = pd.concat([outlines.iloc[:8], outlines.iloc[8:]])
        twice.index = [*range(8), *range(8)]
        m = InteractiveMap().lines(twice, column="n", resample=True)
        (renderer,) = hv.render(m.render()).renderers
        assert set(renderer.data_source.data["n"]) == set(range(16))


class TestAFrameSurvivesIntoTheImage:
    """``set_bounds`` has to hold on the saved image, not only on the live map.

    The frame was kept for a raster alone but dropped the moment the map gained a shapes layer or a
    projection: it was handed to whichever backend was current when ``render`` ran rather than to
    matplotlib, which draws the image, so the picture was cut to its layers instead of the asked-for
    region (#942). The raster covers a ninth of the frame, so an image that keeps the frame is mostly the
    blank page and one that drops it is mostly colour.
    """

    @pytest.fixture
    def small(self):
        """A small raster off in one corner of a frame nine times its width and height."""
        values = np.linspace(-40, 40, 2500, dtype="float32").reshape(50, 50)
        place = GeoReference(geo=(8, 0.01, 0, 50, 0, -0.01), epsg=4326)
        return Dataset.from_array(values, geo_ref=place, no_data_value=-999)

    @pytest.fixture
    def near(self):
        """Two points inside the raster — the shapes layer that used to crop the frame to itself."""
        return gpd.GeoDataFrame(
            geometry=gpd.points_from_xy([8.1, 8.4], [49.6, 49.9]), crs=4326
        )

    def test_a_raster_alone_keeps_its_frame(self, saved, small):
        """The one case that already worked, pinned so it stays working."""
        m = InteractiveMap(crs=4326).field(small, cmap="autumn")
        m.set_bounds((6, 47.5, 10.5, 52))
        assert _coloured(saved(m)) < 0.1

    def test_a_shapes_layer_does_not_drop_the_frame(self, saved, small, near):
        """A raster plus points: the image was cut to the raster before #942."""
        m = InteractiveMap(crs=4326).field(small, cmap="autumn").points(near)
        m.set_bounds((6, 47.5, 10.5, 52))
        assert _coloured(saved(m)) < 0.1

    def test_a_projection_does_not_drop_the_frame(self, saved, small):
        """A projection took the same path and lost the frame the same way."""
        m = (
            InteractiveMap(crs=4326)
            .field(small, cmap="autumn")
            .projection("PlateCarree")
        )
        m.set_bounds((6, 47.5, 10.5, 52))
        assert _coloured(saved(m)) < 0.1

    def test_a_metre_frame_is_right_on_a_robinson_image(self, saved):
        """DoD: a frame given in EPSG:3857 lands on an image drawn in Robinson.

        The frame's corners are in the map's CRS (metres here); a projected axis is in the projection's
        own coordinates, so they have to be turned into Robinson's before they can frame it.
        """
        metre = 111_319.0  # one degree east at the equator, in Web-Mercator metres
        values = np.linspace(-40, 40, 2500, dtype="float32").reshape(50, 50)
        place = GeoReference(
            geo=(8 * metre, 0.01 * metre, 0, 50 * metre, 0, -0.01 * metre), epsg=3857
        )
        small = Dataset.from_array(values, geo_ref=place, no_data_value=-999)
        m = InteractiveMap(crs=3857).field(small, cmap="autumn").projection("Robinson")
        m.set_bounds((6 * metre, 47.5 * metre, 10.5 * metre, 52 * metre))
        assert _coloured(saved(m)) < 0.1


class TestAWebMercatorRasterKeepsItsGeographicLayers:
    """A Web-Mercator image drawn with coastlines, a graticule or Natural-Earth features (#937).

    A Web-Mercator map has no explicit ``projection()`` — EPSG:3857 is Bokeh's own default — so a saved
    image is restyled for matplotlib and drawn on plain axes. The raster sits in metres, but the
    Natural-Earth reference layers are cut in lon/lat whatever the display CRS is, so the axes autoranged
    to the degree layers and pushed the metre raster off-frame: the image came out blank but for the colour
    bar, and a raster small enough that the two ranges did not even overlap raised ``ValueError: 'vertices'
    must be 2D with shape (N, 2)``. Stating the map's Web-Mercator projection on the matplotlib figure lets
    cartopy lay the geographic layers out in the same metres as the raster, so the raster is drawn.
    """

    @pytest.fixture
    def half_degree(self):
        """A raster half a degree wide — too small for its metre range to overlap the degree axes."""
        values = np.linspace(-40, 40, 2500, dtype="float32").reshape(50, 50)
        place = GeoReference(geo=(8, 0.01, 0, 50, 0, -0.01), epsg=4326)
        return Dataset.from_array(values, geo_ref=place, no_data_value=-999)

    def test_a_raster_alone_is_still_drawn(self, saved, world):
        """The case that already worked, pinned: a bare raster save is left on its plain axes."""
        m = InteractiveMap(crs=3857).field(world, cmap="RdBu_r")
        assert _coloured(saved(m)) > 0.3

    def test_coastlines_do_not_blank_the_raster(self, saved, world):
        """DoD: the world raster and its coastlines are both in the image (blank at ~0.01 before)."""
        m = InteractiveMap(crs=3857).field(world, cmap="RdBu_r").coastlines()
        assert _coloured(saved(m)) > 0.3

    def test_a_graticule_does_not_blank_the_raster(self, saved, world):
        """DoD: the same holds for a graticule (mostly blank at ~0.11 before)."""
        m = InteractiveMap(crs=3857).field(world, cmap="RdBu_r").graticule()
        assert _coloured(saved(m)) > 0.3

    def test_features_do_not_blank_the_raster(self, saved, world):
        """DoD: and for Natural-Earth features (mostly blank at ~0.11 before)."""
        m = InteractiveMap(crs=3857).field(world, cmap="RdBu_r").features(land=True)
        assert _coloured(saved(m)) > 0.3

    def test_a_small_raster_with_coastlines_is_saved(self, saved, half_degree):
        """DoD: the half-degree raster raised ``ValueError`` before; now it saves and shows."""
        m = InteractiveMap(crs=3857).field(half_degree, cmap="RdBu_r").coastlines()
        assert _coloured(saved(m)) > 0.3
