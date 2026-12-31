"""A choropleth has the same classes on the web tier and on the static one."""

from dataclasses import replace

import pytest
from matplotlib import colormaps
from pyramids.feature import FeatureCollection

pytest.importorskip("maplibre")

from digitalearth import Map, to_backend
from digitalearth.base.spec import FigureSpec, LayerSpec
from digitalearth.web import WebMap

SCHEMES = [
    "quantiles",
    "percentiles",
    "natural_breaks",
    "fisher_jenks",
    "std_mean",
    "equal_interval",
]


@pytest.fixture(scope="module")
def states():
    """The sixteen German states with the values 0 to 15; they have 116 parts together."""
    read = FeatureCollection.read_file("examples/data/germany_adm1.geojson")
    read = read.to_crs(4326)
    read["size"] = range(len(read))
    return read


@pytest.fixture(scope="module")
def areas():
    """Three unit boxes with `size` 2, 5 and 8 — the #947 reproduction."""
    import geopandas as gpd
    from shapely.geometry import box

    shapes = [box(i, 0, i + 1, 1) for i in range(3)]
    frame = gpd.GeoDataFrame({"size": [2.0, 5.0, 8.0]}, geometry=shapes, crs=4326)
    return FeatureCollection(frame)


def _scale(scene):
    """Return the colour scale the one layer of a map records."""
    return scene.get_layer(scene.layer_ids[0]).symbology.encoding("color").scale


class TestTheSameClasses:
    """One table gives one set of classes, whichever tier draws it (#888)."""

    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_the_limits_agree(self, states, scheme):
        """Areas of several parts have the same limits on both tiers."""
        asked = {"column": "size", "scheme": scheme, "k": 3}
        web = WebMap().choropleth(states, **asked)
        with Map(crs=4326) as static:
            static.choropleth(states, **asked)
            assert _scale(static).breaks == pytest.approx(_scale(web).breaks)


def _fill(scene):
    """Return the paint of the one layer of a web map."""
    return scene.layers[0].paint


class TestRedrawn:
    """A choropleth of one tier drawn on the other (#886)."""

    def test_on_the_web(self, states):
        """The paint is the one `WebMap.choropleth()` gives for the same request, opacity included."""
        asked = {"column": "size", "scheme": "quantiles", "k": 3, "cmap": "YlGnBu"}
        with Map(crs=4326) as static:
            static.choropleth(states, opacity=0.4, **asked)
            copy = to_backend(static.figure_spec, "web")
        direct = WebMap().choropleth(states, opacity=0.4, **asked)
        assert _fill(copy) == _fill(direct)

    def test_a_colormap_given_as_an_object(self, states):
        """One matplotlib knows is recorded by its name, for this tier's own figures too."""
        with Map(crs=4326) as static:
            static.choropleth(states, column="size", cmap=colormaps["magma"])
            figure = static.figure_spec
            assert "#fcfdbf" in _fill(to_backend(figure, "web"))["fill-color"]
            with to_backend(figure, "static") as copy:
                assert copy.artist(copy.layer_ids[0]).get_cmap().name == "magma"

    def test_a_ramp_runs_where_it_ran(self, states):
        """The limits the caller set are kept, and not measured again."""
        with Map(crs=4326) as static:
            static.choropleth(states, column="size", vmin=0, vmax=30)
            copy = to_backend(static.figure_spec, "web")
        assert _scale(copy).as_limits() == (0.0, 30.0)
        assert 30.0 in _fill(copy)["fill-color"]

    def test_on_the_static_tier(self, states):
        """The limits and the opacity of the web map are drawn."""
        web = WebMap().choropleth(
            states, "size", scheme="quantiles", k=3, cmap="YlGnBu", opacity=0.4
        )
        with to_backend(web.figure_spec, "static") as copy:
            artist = copy.artist(copy.layer_ids[0])
            assert artist.norm.boundaries.tolist() == [0.0, 5.0, 10.0, 15.0]
            assert (artist.get_cmap().name, artist.get_alpha()) == ("YlGnBu", 0.4)

    def test_a_ramp_on_the_static_tier(self, states):
        """The ramp runs between the two values the web map measured, in its colours."""
        web = WebMap().choropleth(states, "size", scheme=None, cmap="magma")
        with to_backend(web.figure_spec, "static") as copy:
            artist = copy.artist(copy.layer_ids[0])
            assert (artist.norm.vmin, artist.norm.vmax) == (0.0, 15.0)
            assert (artist.get_cmap().name, artist.get_alpha()) == ("magma", None)

    def test_a_figure_saved_before_the_colormap_was_recorded(self, states):
        """It keeps its classes, and is drawn in the static tier's own colours."""
        web = WebMap().choropleth(states, "size", scheme="quantiles", k=3)
        (layer,) = web.figure_spec.layers
        props = {**layer.symbology.props}
        del props["palette"]
        older = replace(layer, symbology=replace(layer.symbology, props=props))
        figure = replace(web.figure_spec, layers=web.figure_spec.layers.replace(older))
        with to_backend(figure, "static") as copy, Map(crs=4326) as own:
            own.choropleth(states, column="size", scheme="quantiles", k=3)
            drawn, usual = (m.artist(m.layer_ids[0]) for m in (copy, own))
            assert drawn.norm.boundaries.tolist() == [0.0, 5.0, 10.0, 15.0]
            assert drawn.get_cmap().name == usual.get_cmap().name

    def test_its_own_layers_are_left_alone(self, states):
        """A web map drawn on the web keeps the paint it was given, whatever it is."""
        web = WebMap().choropleth(
            states, "size", outline_color="#ff0000", name="states"
        )
        web.restyle("states", fill_opacity=0.1)
        copy = to_backend(web.figure_spec, "web")
        assert _fill(copy) == _fill(web)
        assert _fill(copy)["fill-outline-color"] == "#ff0000"

    @pytest.mark.parametrize("backend", ["static", "web"])
    def test_a_layer_without_a_column_is_refused_by_name(self, states, backend):
        """It used to be a `KeyError`, or one flat blue."""
        figure = WebMap().polygons(states, name="states").figure_spec
        (layer,) = figure.layers
        bare = LayerSpec("states", "choropleth", source_id=layer.source_id)
        figure = FigureSpec(
            panels=figure.panels,
            layers=figure.layers.replace(bare),
            sources=figure.sources,
        )
        with pytest.raises(ValueError, match="'states'.*does not say which column"):
            to_backend(figure, backend)


@pytest.mark.parametrize("method", ["voronoi", "quadtree", "hexbin", "cartogram"])
def test_areas_worked_out_while_drawn_are_refused_by_name(states, method):
    """The figure holds the points or the shapes they were made from, which are not what the map showed."""
    data, asked = states, {"column": "size"}
    if method == "cartogram":
        asked["scale"] = "size"
    else:
        data = states.set_geometry(states.geometry.representative_point())
    with Map(crs=4326) as static:
        getattr(static, method)(data, name="cells", **asked)
        figure = static.figure_spec
    with pytest.raises(ValueError, match=rf"'cells'.*{method}\(\)"):
        to_backend(figure, "web")


class TestPolygonsColouredByAColumn:
    """`polygons(column=...)` keeps the colours #886 carries for `choropleth()`, across tiers (#947)."""

    def test_the_static_copy_is_filled_by_the_column(self, areas):
        """A ramp the web tier drew is re-read as a choropleth and filled on the static one."""
        from matplotlib.colors import to_hex

        source = WebMap().polygons(areas, column="size", cmap="YlGnBu")
        with to_backend(source.figure_spec, "static") as copy:
            artist = copy.artist(copy.layer_ids[0])
            artist.update_scalarmappable()
            drawn = [to_hex(colour) for colour in artist.get_facecolor()]
        assert drawn == ["#ffffd9", "#40b5c4", "#081d58"]

    def test_polygons_without_a_column_stay_outlines_on_the_static_tier(self, areas):
        """No column means no colour field, so the layer is left a `polygons` layer, drawn as outlines."""
        source = WebMap().polygons(areas)
        with to_backend(source.figure_spec, "static") as copy:
            assert copy.get_layer(copy.layer_ids[0]).kind == "polygons"

    def test_a_foreign_polygon_layer_is_painted_from_its_column(self, areas):
        """A ramp the interactive tier drew is painted here from its column, not one flat `#3388ff`."""
        pytest.importorskip("geoviews")
        from digitalearth.interactive import InteractiveMap

        source = InteractiveMap().polygons(areas, column="size", cmap="YlGnBu")
        fill = _fill(to_backend(source.figure_spec, "web"))["fill-color"]
        assert "#3388ff" not in str(fill)
        assert 2.0 in fill
        assert 8.0 in fill
        assert "#ffffd9" in str(fill)
        assert "#081d58" in str(fill)
