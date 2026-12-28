"""Every layer of a projected map lies where the projection puts it, whichever of the two is asked for first.

A raster added before `projection()` used to keep the coordinates of the live map, and several rasters kept them in
either order. These draw the map and read the region its axes cover.
"""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, DatasetCollection, GeoReference

from digitalearth.interactive import InteractiveMap
from digitalearth.interactive.builders.sizes import GroundRadius

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")

#: Where Robinson puts the raster below, in metres: west, east, south, north.
PLACE = (-5_527_259, 1_105_452, 2_566_850, 6_336_039)


@pytest.fixture(scope="module")
def raster():
    """Three bands over the north Atlantic, 60 W to 12 E and 24 N to 60 N, in EPSG:4326."""
    ramp = np.tile(np.linspace(0, 1, 36, dtype="float32"), (18, 1))
    bands = np.stack([ramp, 1 - ramp, np.full_like(ramp, 0.5)])
    place = GeoReference(geo=(-60, 2, 0, 60, 0, -2), epsg=4326)
    return Dataset.from_array(bands, geo_ref=place, no_data_value=-9999)


@pytest.fixture(scope="module")
def sites():
    """Forty points spread over the whole raster."""
    rng = np.random.default_rng(4)
    x, y = rng.uniform(-60, 12, 40), rng.uniform(24, 60, 40)
    return gpd.GeoDataFrame({"depth": x}, geometry=gpd.points_from_xy(x, y), crs=4326)


LAYERS = {
    "field": lambda m, raster, sites: m.field(raster),
    "quadmesh": lambda m, raster, sites: m.quadmesh(raster),
    "quadmesh rasterized": lambda m, raster, sites: m.quadmesh(raster, rasterize=True),
    "contours": lambda m, raster, sites: m.contours(raster, levels=[0.02, 0.5, 0.98]),
    "filled contours": lambda m, raster, sites: m.contours(
        raster, levels=[0.02, 0.5, 0.98], filled=True
    ),
    "rgb": lambda m, raster, sites: m.rgb(raster, bands=[1, 2, 3]),
    "class_raster": lambda m, raster, sites: m.class_raster(raster, [1, 2]),
    "large_image": lambda m, raster, sites: m.large_image(raster),
    "timecube": lambda m, raster, sites: m.timecube(
        DatasetCollection(raster, 2, datasets=[raster, raster])
    ),
    "hexbin": lambda m, raster, sites: m.hexbin(sites, gridsize=8),
    "kde": lambda m, raster, sites: m.kde(sites, cut=0),
    "ground circles": lambda m, raster, sites: m.points(sites, size=GroundRadius(1e5)),
    "datashade": lambda m, raster, sites: m.datashade(sites, dynamic=False),
    "live datashade": lambda m, raster, sites: m.datashade(sites),
    "inspected datashade": lambda m, raster, sites: m.datashade(sites, inspect=True),
    "own column names": lambda m, raster, sites: m.rasterize(
        _named_points(sites, m.crs), dynamic=False
    ),
}


def _named_points(sites, epsg):
    """The points as a plain element whose axes have names of the caller's own."""
    x, y = sites.to_crs(epsg).geometry.x, sites.to_crs(epsg).geometry.y
    return hv.Points({"lon": x, "lat": y}, ["lon", "lat"])


def _covered(m) -> tuple:
    """The region the axes of the drawn map cover: west, east, south, north."""
    axes = hv.render(m.render(), backend="matplotlib").axes[0]
    return (*axes.get_xlim(), *axes.get_ylim())


class TestALayerLiesWhereTheProjectionPutsIt:
    """A Robinson map of the north Atlantic is a few thousand kilometres wide, and so are its axes."""

    @pytest.mark.parametrize("epsg", [4326, 3857])
    @pytest.mark.parametrize("first", ["layer", "projection"])
    @pytest.mark.parametrize("kind", LAYERS)
    def test_the_axes_cover_the_layer(self, raster, sites, kind, first, epsg):
        """In the live map's coordinates the axes would run to 12 degrees, or to the edge of Web Mercator."""
        m = InteractiveMap(crs=epsg)
        if first == "projection":
            m.projection("Robinson")
        LAYERS[kind](m, raster, sites)
        if first == "layer":
            m.projection("Robinson")
        assert _covered(m) == pytest.approx(PLACE, abs=700_000)

    def test_without_the_projection_the_live_map_is_back(self, raster):
        """The raster is drawn again in the map's own coordinates."""
        m = InteractiveMap(crs=4326).projection("Robinson").field(raster)
        m.rgb(raster, bands=[1, 2, 3]).projection(None)
        figure = hv.render(m.render())
        assert -61 < figure.x_range.start < figure.x_range.end < 13

    def test_another_projection_replaces_the_first(self, raster):
        """A colour image is warped for one projection, and has to be warped again for the next."""
        m = InteractiveMap(crs=4326).projection("PlateCarree")
        m.rgb(raster, bands=[1, 2, 3]).projection("Robinson")
        assert _covered(m) == pytest.approx(PLACE, abs=700_000)

    def test_asking_for_the_same_projection_again_draws_nothing_anew(self, raster):
        """A raster is read and warped for each drawing, which may take long."""
        m = InteractiveMap(crs=4326).field(raster)
        live = m.layers[0]
        assert m.projection(None).layers[0] is live
        projected = m.projection("Robinson").layers[0]
        assert m.projection("Robinson").layers[0] is projected

    def test_a_hidden_raster_stays_hidden(self, raster):
        """Drawing a layer again keeps what the map says about it."""
        m = InteractiveMap(crs=4326).field(raster, visible=False).projection("Robinson")
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["visible"] is False

    def test_a_callers_own_element_is_left_alone(self, raster):
        """There is nothing to draw it again from."""
        own = gv.Points([(0, 40)])
        m = InteractiveMap(crs=4326).field(raster).add_layer(own).projection("Robinson")
        assert any(layer is own for layer in m.layers)

    def test_the_dashboard_composes_the_layers_drawn_again(self, raster):
        """It reads the map's layers itself, without going through `render()`."""
        m = InteractiveMap(crs=4326).field(raster).projection("Robinson")
        drawn = m._reconcile_view(m.layers, {})
        axes = hv.render(drawn, backend="matplotlib").axes[0]
        assert axes.get_xlim() == pytest.approx(PLACE[:2], abs=700_000)


class TestAnImageOutOfSight:
    """A globe shows one side of the world, and a CRS made for a country little more than that country."""

    @pytest.mark.parametrize("name", ["Orthographic", 3035])
    @pytest.mark.parametrize("kind", ["rgb", "class_raster"])
    def test_an_image_on_the_far_side_draws_nothing(self, kind, name):
        """There is no region to lay it out for, which is no error."""
        place = GeoReference(geo=(160, 1, 0, -20, 0, -1), epsg=4326)
        far = Dataset.from_array(
            np.ones((3, 10, 10), "float32"), geo_ref=place, no_data_value=-1
        )
        m = InteractiveMap(crs=4326)
        getattr(m, kind)(far, bands=[1, 2, 3])
        axes = hv.render(m.projection(name).render(), backend="matplotlib").axes[0]
        assert np.asarray(axes.images[0].get_array())[..., 3].max() == 0

    def test_it_does_not_widen_a_map_of_other_layers(self, sites):
        """The map is framed on what there is to see."""
        place = GeoReference(geo=(160, 1, 0, -20, 0, -1), epsg=4326)
        far = Dataset.from_array(
            np.ones((3, 10, 10), "float32"), geo_ref=place, no_data_value=-1
        )
        m = InteractiveMap(crs=4326).points(sites).rgb(far, bands=[1, 2, 3])
        west, east, _, _ = _covered(m.projection("Orthographic"))
        assert -6e6 < west < east < 3e6


class TestColourImagesUnderAProjection:
    """A true-colour image and a class raster keep their colours when they are warped."""

    @staticmethod
    def _pixels(m) -> np.ndarray:
        """The image the map draws, top row first, as red, green, blue and alpha between 0 and 1."""
        axes = hv.render(m.render(), backend="matplotlib").axes[0]
        return np.asarray(axes.images[0].get_array(), dtype="float64")

    def test_an_rgb_image_keeps_its_colours(self, raster):
        """Red grows to the east and green to the west, as the bands do."""
        m = InteractiveMap(crs=4326).rgb(raster, bands=[1, 2, 3])
        middle = self._pixels(m.projection("Robinson"))[9]
        assert middle[4, 0] < 0.3 < 0.7 < middle[-4, 0]
        assert middle[4, 1] > 0.7 > 0.3 > middle[-4, 1]

    def test_what_the_raster_does_not_cover_is_see_through(self, raster):
        """The corners of the warped rectangle lie outside the raster."""
        m = InteractiveMap(crs=4326).rgb(raster, bands=[1, 2, 3])
        pixels = self._pixels(m.projection("Robinson"))
        assert (pixels[0, 0, 3], pixels[9, 18, 3]) == (0, 1)

    def test_a_class_raster_is_drawn_in_the_colours_of_its_classes(self, raster):
        """Where one class has nearly all of the cell, the cell has its colour."""
        m = InteractiveMap(crs=4326)
        m.class_raster(raster, [1, 2], colors=["#ff0000", "#0000ff"])
        middle = self._pixels(m.projection("Robinson"))[9]
        assert middle[-3, :3] == pytest.approx([1, 0, 0], abs=0.2)
        assert middle[3, :3] == pytest.approx([0, 0, 1], abs=0.2)
