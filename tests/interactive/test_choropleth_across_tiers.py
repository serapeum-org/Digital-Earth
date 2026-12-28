"""A choropleth carried between the interactive tier and the static one (#886)."""

from dataclasses import replace

import pytest
from pyramids.feature import FeatureCollection

pytest.importorskip("geoviews")

from digitalearth import Map, to_backend
from digitalearth.base.spec import FigureSpec, LayerSpec
from digitalearth.interactive import InteractiveMap

ASKED = {"column": "size", "scheme": "quantiles", "k": 3}


@pytest.fixture(scope="module")
def states():
    """The sixteen German states with the values 0 to 15; `size` is not the first column."""
    read = FeatureCollection.read_file("examples/data/germany_adm1.geojson")
    read = read.to_crs(4326)
    read["size"] = range(len(read))
    return read


def _style(scene):
    """Return the options the one layer of an interactive map is drawn with."""
    (drawn,) = scene._renderer.drawn.values()
    return dict(drawn.style)


def test_on_the_interactive_tier(states):
    """The options are the ones `InteractiveMap.choropleth()` gives for the same request."""
    with Map(crs=4326) as static:
        static.choropleth(states, cmap="YlGnBu", opacity=0.4, **ASKED)
        copy = to_backend(static.figure_spec, "interactive")
    direct = InteractiveMap().choropleth(states, cmap="YlGnBu", opacity=0.4, **ASKED)
    assert _style(copy) == _style(direct)


def test_a_ramp_runs_where_it_ran(states):
    """The limits the caller set are kept."""
    with Map(crs=4326) as static:
        static.choropleth(states, column="size", vmin=0, vmax=30)
        copy = to_backend(static.figure_spec, "interactive")
    style = _style(copy)
    assert (style["color"], tuple(style["clim"])) == ("size", (0.0, 30.0))


@pytest.mark.parametrize(
    "scheme",
    ["quantiles", "categorical"],
)
def test_colours_given_one_by_one(states, scheme):
    """A list of colours is drawn, for classes and for values."""
    from matplotlib.colors import to_hex

    states = states.assign(kind=["a", "b", "c", "a"] * 4)
    column = "kind" if scheme == "categorical" else "size"
    asked = ["#ff0000", "#00ff00", "#0000ff"]
    source = InteractiveMap().choropleth(
        FeatureCollection(states), column, scheme=scheme, k=3, cmap=asked
    )
    with to_backend(source.figure_spec, "static") as copy:
        artist = copy.artist(copy.layer_ids[0])
        artist.update_scalarmappable()
        drawn = {to_hex(colour) for colour in artist.get_facecolor()}
    assert len(drawn) == 3
    assert {"#ff0000", "#0000ff"} <= drawn


def test_a_layer_without_a_column_is_refused_by_name(states):
    """It used to be coloured by the first column of the table."""
    figure = InteractiveMap().polygons(states, name="states").figure_spec
    (layer,) = figure.layers
    bare = LayerSpec("states", "choropleth", source_id=layer.source_id)
    figure = FigureSpec(
        panels=figure.panels,
        layers=figure.layers.replace(bare),
        sources=figure.sources,
    )
    with pytest.raises(ValueError, match="'states'.*does not say which column"):
        to_backend(figure, "interactive")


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
        to_backend(figure, "interactive")


def test_a_ramp_that_measured_itself_has_a_key_and_a_style(states, tmp_path):
    """The interactive tier leaves the limits to the browser, so they are measured for the static one."""
    source = InteractiveMap().choropleth(states, "size", cmap="magma", name="w")
    with to_backend(source.legend().figure_spec, "static") as copy:
        scale = copy.get_layer("w").symbology.encoding("color").scale
        assert scale.as_limits() == (0.0, 15.0)
        with pytest.raises(ValueError, match="without steps"):
            copy.save_style(tmp_path / "w.sld")


def test_a_ramp_over_text_is_refused_with_a_way_out(states):
    """The browser colours it by value; the static tier has no numbers to run a ramp through."""
    figure = InteractiveMap().choropleth(states, "shapeName").figure_spec
    with pytest.raises(ValueError, match='scheme="categorical"'):
        to_backend(figure, "static")


def test_a_ramp_of_flat_colours_stays_flat(states):
    """The browser gives each colour of a list an equal part of the ramp, and the static copy does too."""
    asked = ["#ff0000", "#00ff00", "#0000ff"]
    source = InteractiveMap().choropleth(states, "size", cmap=asked)
    with to_backend(source.figure_spec, "static") as copy:
        edges = copy.artist(copy.layer_ids[0]).norm.boundaries
        assert edges.tolist() == pytest.approx([0, 5, 10, 15])


def test_a_ramp_that_was_blended_stays_blended(states):
    """The web tier records the list it blends, and the browser would draw it as bands."""
    with Map(crs=4326) as static:
        figure = static.choropleth(states, column="size").figure_spec
        (layer,) = figure.layers
        listed = replace(layer.symbology, props={"palette": ["#ff0000", "#0000ff"]})
        layers = figure.layers.replace(replace(layer, symbology=listed))
        copy = to_backend(replace(figure, layers=layers), "interactive")
    cmap = _style(copy)["cmap"]
    assert (len(cmap), cmap[0], cmap[-1]) == (256, "#ff0000", "#0000ff")
