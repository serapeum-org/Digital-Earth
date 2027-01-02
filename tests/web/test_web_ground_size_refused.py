"""A points layer recorded at a size on the ground is refused by name.

`points(size=GroundRadius(500))` draws each point as a circle of 500 m on the ground. A figure records it as a
`points` layer with the recipe `footprint` and the size in metres. This map draws point markers at a size in
pixels, and drew such a layer as circles of 5 pixels without a word: the picture no longer said how large
anything was.

A layer with that recipe is now refused when it is drawn, by the layer's id and the size it records. A layer
of markers in pixels is drawn as before.
"""

import pytest

pytest.importorskip("maplibre")

from collections.abc import Callable, Iterator  # noqa: E402
from dataclasses import replace  # noqa: E402

import geopandas as gpd  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth import (  # noqa: E402
    GroundEllipse,
    GroundRadius,
    GroundRectangle,
    Map,
    to_backend,
)
from digitalearth.base.ground import FOOTPRINT  # noqa: E402
from digitalearth.base.spec import FigureSpec, LayerSpec, Symbology  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402
from digitalearth.web.builders.vector import _refuse_ground_size  # noqa: E402

#: What a refusal always says, whatever the shape.
REFUSAL = "does not draw a size on the ground"


@pytest.fixture
def sites() -> FeatureCollection:
    """Return two points with a column of radii.

    Returns:
        A feature collection in EPSG:4326.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"reach": [100.0, 200.0]},
            geometry=[Point(5.0, 50.0), Point(6.0, 51.0)],
            crs=4326,
        )
    )


@pytest.fixture
def recorded(sites) -> Iterator[Callable[[object], FigureSpec]]:
    """Return a function that records the points as a static map draws them at a size.

    The static map stays open until the test ends, because its figure names the points it holds in memory.

    Args:
        sites: The points.

    Yields:
        A function from what `points(size=)` is given to the figure, whose one layer is named `sites`.
    """
    opened: list[Map] = []

    def record(size: object) -> FigureSpec:
        """Draw the points at `size` on a static map and return its figure."""
        static = Map(crs=4326).points(sites, size=size, name="sites")
        opened.append(static)
        return static.figure_spec

    yield record
    for static in opened:
        static.close()


class TestMarkersInPixels:
    """A layer of markers in pixels is drawn as it was."""

    def test_the_builder_draws_the_size_it_is_given(self, sites):
        """`size=` is a radius in pixels on this map."""
        paint = WebMap().points(sites, size=6).get_layer("circle-1").symbology.props
        assert paint["paint"]["circle-radius"] == 6.0

    def test_a_recorded_layer_of_markers_is_drawn(self, recorded):
        """A figure whose points are markers in pixels draws here as circles."""
        web_map = to_backend(recorded(6), backend="web")
        assert web_map.layer_ids == ["sites"]
        assert web_map.get_layer("sites").symbology.props["maplibre_type"] == "circle"
        assert sorted(web_map._renderer.drawn) == ["sites"]


class TestASizeOnTheGround:
    """A layer recorded at a size on the ground is refused when it is drawn."""

    @pytest.mark.parametrize(
        "size, also",
        [
            (GroundRadius(50_000), "the static map and the interactive map draw it"),
            (GroundRadius("reach"), "the static map and the interactive map draw it"),
            (GroundEllipse(50_000, 20_000), "the static map draws it"),
            (GroundRectangle(1_000, 500), "the static map draws it"),
        ],
    )
    def test_a_replayed_figure_is_refused_by_name(self, recorded, size, also):
        """The refusal names the layer, the size it records and the maps that draw it.

        Test scenario:
            Before the fix each of these drew `{"circle-color": "#3388ff", "circle-radius": 5}`.
        """
        figure = recorded(size)
        with pytest.raises(ValueError, match=REFUSAL) as refusal:
            to_backend(figure, backend="web")
        message = str(refusal.value)
        assert "markers at a size in pixels" in message
        assert "'sites'" in message
        assert repr(size) in message
        assert message.endswith(also)

    def test_a_figure_drawn_into_a_map_leaves_the_map_as_it_was(self, sites, recorded):
        """The refused layer is not on the map, and what the map drew is."""
        web_map = WebMap().points(sites, name="mine")
        was = web_map.figure_spec
        figure = recorded(GroundRadius(50_000))
        with pytest.raises(ValueError, match=REFUSAL):
            web_map.draw_figure(figure)
        assert web_map.layer_ids == ["mine"]
        assert web_map.figure_spec == was

    def test_a_description_put_in_place_of_a_layer_is_refused(self, sites):
        """`replace_layer` draws the description it is given, and refuses this one the same way."""
        web_map = WebMap().points(sites, name="sites")
        drawn = web_map.get_layer("sites")
        on_the_ground = replace(
            drawn,
            symbology=GroundRadius(500).described(
                Symbology(props=dict(drawn.symbology.props))
            ),
        )
        with pytest.raises(ValueError, match=REFUSAL):
            web_map.replace_layer(on_the_ground)
        assert web_map.get_layer("sites") == drawn

    def test_a_layer_that_names_the_recipe_and_records_no_size_is_refused(self, sites):
        """A description that says its points have a size on the ground, and gives none, is not drawn.

        Args:
            sites: Two points with a column of radii.

        Test scenario:
            The recipe `footprint` with no `radius`, `ellipse` or `rectangle` beside it cannot be read back
            as a size. It is refused for that, and the layer on the map stays the one that was drawn.
        """
        web_map = WebMap().points(sites, name="sites")
        drawn = web_map.get_layer("sites")
        no_size = replace(
            drawn,
            symbology=replace(
                drawn.symbology, props={**drawn.symbology.props, "via": FOOTPRINT}
            ),
        )
        with pytest.raises(ValueError, match="does not say how large"):
            web_map.replace_layer(no_size)
        assert web_map.get_layer("sites") == drawn, (
            "the refused description replaced the layer"
        )


class TestWhatTheCheckLetsThrough:
    """`_refuse_ground_size` refuses a points layer drawn by the recipe `footprint`, and nothing else."""

    @pytest.mark.parametrize(
        "kind, props",
        [
            ("points", {"via": "geometry"}),
            ("points", {"radius": 500}),
            ("polygons", {"via": FOOTPRINT, "radius": 500}),
        ],
        ids=["another-recipe", "a-size-and-no-recipe", "another-kind"],
    )
    def test_a_layer_that_is_not_points_on_the_ground_is_let_through(self, kind, props):
        """The check returns without a word for a layer it is not about.

        Args:
            kind: The layer's kind.
            props: What its symbology records.

        Test scenario:
            A figure of another map may record a recipe of its own; a size with no recipe beside it is not
            a size on the ground; and the recipe on a layer that is not points is not this check's to refuse.
        """
        layer = LayerSpec("sites", kind, symbology=Symbology(props=props))
        assert _refuse_ground_size(layer) is None, (
            f"a {kind!r} layer recording {props} was refused"
        )
