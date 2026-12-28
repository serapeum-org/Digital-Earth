"""What the web tier declares, held against what it actually draws (U-1, #294).

A declaration is only worth reading if it is true. `api.BACKEND_CAPABILITIES` is derived from these rows, a
dispatcher routes a figure by them, and the support matrix the docs build will print them — so a row that
claims a kind nothing draws, or a channel nothing carries, is worse than no row at all
(`planning/refactor/backends/api-unification.md` §2, "`hasattr` capability lies").

These are the three questions that keep this tier's row honest:

* **every declared kind is drawn from its description** — `DESCRIBED_AND_DRAWN` below names the builder call
  that produces each one, so a kind added to the declaration with nothing behind it fails here. There used to
  be a second bucket, `DRAWN_BUT_NOT_DESCRIBED`, for the four kinds a builder drew straight onto the widget
  without recording a layer — a basemap, terrain, a point cloud and a glTF model. Recording no layer is what
  left them unaddressable by `set_visible`/`move_layer`/`replace_layer`, so they record one now and the bucket
  is gone; `WEB_UNDRAWN_KINDS` in `tests/base/test_renderer_conformance.py`, the reason half of the same
  bookkeeping, emptied with it.
* **every declared channel reaches the layer** — each one is given to a builder and read back off the
  recorded symbology, and the `data_driven` ones are read back as MapLibre *expressions* over a column
  rather than as constants.
* **the schemes are the shared classifier's**, which is contract C4: one `scheme`/`k` pair cuts the same
  classes here as on every other tier.
"""

import subprocess
import sys

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon

from digitalearth.base.capabilities import Capabilities
from digitalearth.base.spec import Scale

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.web import VectorTileSource, WebMap  # noqa: E402
from digitalearth.web.capabilities import CAPABILITIES  # noqa: E402
from digitalearth.web.render.renderer import DRAWN_KINDS, drawer_for  # noqa: E402

#: The raster every field builder here is given. Read from the repo root, as the rest of the suite does.
DEM_PATH = "examples/data/acc4000.tif"

#: A contour interval `acc4000` actually has levels for — its band carries no variable `auto_style` knows,
#: so `contours()` asks for one rather than guessing.
CONTOUR_INTERVAL = 50.0


def _points() -> gpd.GeoDataFrame:
    """Return two points in EPSG:4326 with a numeric, a nominal and a height column.

    Returns:
        The collection every vector builder below is given.
    """
    return gpd.GeoDataFrame(
        {"value": [1.0, 2.0], "label": ["a", "b"], "storeys": [10.0, 20.0]},
        geometry=[Point(4.9, 52.4), Point(5.1, 52.1)],
        crs=4326,
    )


def _lines() -> gpd.GeoDataFrame:
    """Return two lines in EPSG:4326.

    Returns:
        The collection `lines()` is given.
    """
    return gpd.GeoDataFrame(
        {"value": [1.0, 2.0]},
        geometry=[
            LineString([(4.0, 52.0), (5.0, 53.0)]),
            LineString([(5.0, 52.0), (6.0, 53.0)]),
        ],
        crs=4326,
    )


def _trajectories() -> gpd.GeoDataFrame:
    """Return two trajectories in EPSG:4326, each with a per-vertex timestamp array.

    Returns:
        The collection `trips()` is given — two two-vertex paths and a `timestamps` column.
    """
    return gpd.GeoDataFrame(
        {"timestamps": [[0.0, 1.0], [0.0, 2.0]]},
        geometry=[
            LineString([(4.0, 52.0), (5.0, 53.0)]),
            LineString([(5.0, 52.0), (6.0, 53.0)]),
        ],
        crs=4326,
    )


def _polygons() -> gpd.GeoDataFrame:
    """Return two polygons in EPSG:4326 with a numeric and a height column.

    Returns:
        The collection `polygons()`, `choropleth()` and `extrusion()` are given.
    """
    return gpd.GeoDataFrame(
        {"value": [1.0, 2.0], "storeys": [10.0, 20.0]},
        geometry=[
            Polygon([(4.0, 52.0), (5.0, 52.0), (5.0, 53.0), (4.0, 53.0)]),
            Polygon([(5.0, 52.0), (6.0, 52.0), (6.0, 53.0), (5.0, 53.0)]),
        ],
        crs=4326,
    )


def _building_surfaces() -> gpd.GeoDataFrame:
    """Return a few 3-D (Polygon Z) building surfaces with a ``surface_type`` column, in EPSG:4326.

    Returns:
        The collection `buildings()` is given — a wall and a roof slope that colour apart by surface type.
    """
    return gpd.GeoDataFrame(
        {"surface_type": ["WallSurface", "RoofSurface"]},
        geometry=[
            Polygon(
                [
                    (4.0, 52.0, 0.0),
                    (4.001, 52.0, 0.0),
                    (4.001, 52.0, 10.0),
                    (4.0, 52.0, 10.0),
                ]
            ),
            Polygon([(4.0, 52.0, 10.0), (4.001, 52.0, 10.0), (4.0005, 52.0005, 13.0)]),
        ],
        crs=4326,
    )


def _dem():
    """Return the committed raster, for the two contour builders.

    Returns:
        A pyramids `Dataset`.
    """
    from pyramids.dataset import Dataset

    return Dataset.read_file(DEM_PATH)


def _mesh():
    """Return a two-face UGRID mesh (a quad and a triangle), for the `mesh` builder.

    Returns:
        A pyramids `Mesh2d` the `trimesh` builder fan-cuts into three triangles.
    """
    import numpy as np
    from pyramids.netcdf.ugrid.connectivity import Connectivity
    from pyramids.netcdf.ugrid.mesh import Mesh2d

    return Mesh2d(
        node_x=np.array([0.0, 1.0, 1.0, 0.0, 2.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0, 0.5]),
        face_node_connectivity=Connectivity(
            data=np.array([[0, 1, 2, 3], [1, 4, 2, -1]], dtype=np.intp),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )


#: Kinds a builder records as a layer, which the renderer then draws from that description. This is
#: `DRAWN_KINDS`, resolved to the call that produces each one — so a kind whose builder stops recording it
#: fails on the call rather than on a table nobody runs.
DESCRIBED_AND_DRAWN = {
    "graticule": lambda m: m.graticule(spacing=10.0),
    "text": lambda m: m.text(4.9, 52.4, "here"),
    "raster": lambda m: m.field(_dem()),
    "rgb": lambda m: m.rgb_composite(_dem(), bands=(1, 1, 1)),
    "points": lambda m: m.points(_points()),
    # With arrowheads, so the drawer adds every layer the kind can own.
    "lines": lambda m: m.lines(_lines(), arrows=True),
    "polygons": lambda m: m.polygons(_polygons()),
    "choropleth": lambda m: m.choropleth(_polygons(), column="value"),
    "labels": lambda m: m.labels(_points(), "label"),
    "heatmap": lambda m: m.heatmap(_points()),
    "clusters": lambda m: m.cluster(_points()),
    # The big-data GPU routes: described since #396, each a deck.gl GeoJsonLayer with its own tree slot.
    "deck_scatter": lambda m: m.deck_scatter(_points()),
    "deck_polygons": lambda m: m.deck_polygons(_polygons()),
    # Origin→destination arcs and hexagon binning on the GPU, composed into the page's one deck overlay.
    "deck_arc": lambda m: m.arcs(_lines()),
    "deck_hexbin": lambda m: m.hexbin(_points()),
    "deck_grid": lambda m: m.gridbin(_points()),
    "deck_contours": lambda m: m.density_contours(_points()),
    "deck_cells": lambda m: m.cells(
        _points().assign(h3="8928308280fffff"), value="value"
    ),
    "gaussian_splats": lambda m: m.gaussian_splats([[0, 0, 0]], 1, at=(5, 52)),
    "feature_charts": lambda m: m.feature_charts(_points(), ["storeys"]),
    "deck_columns": lambda m: m.columns(_points(), "storeys"),
    # Time-stamped trajectories animated on the GPU, composed into the page's one deck overlay.
    "deck_trips": lambda m: m.trips(_trajectories()),
    # Particles carried by a u/v field, given as two rasters.
    "streamlines": lambda m: m.streamlines(_dem(), _dem()),
    # Shaded relief from a raster-DEM tile set, and an external image draped on four corners.
    "hillshade": lambda m: m.hillshade("https://tiles.example.org/dem/{z}/{x}/{y}.png"),
    "image_overlay": lambda m: m.image_overlay(
        "https://example.org/scan.png", [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
    ),
    "video_overlay": lambda m: m.video_overlay(
        "https://example.org/loop.mp4",
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    ),
    "bivariate_choropleth": lambda m: m.bivariate(
        _polygons(),
        "value",
        "storeys",
        n=2,
        matrix=(("#eee", "#00f"), ("#f00", "#808")),
    ),
    "nightshade": lambda m: m.nightshade("2026-06-21T12:00"),
    "extrusion": lambda m: m.extrusion(_polygons(), height=30.0),
    # Semantic 3-D city-model surfaces (Polygon Z) as a deck.gl SimpleMeshLayer, coloured by surface_type (CM-6).
    "buildings": lambda m: m.buildings(_building_surfaces()),
    "contours": lambda m: m.contours(_dem(), interval=CONTOUR_INTERVAL),
    "filled_contours": lambda m: m.contours(
        _dem(), interval=CONTOUR_INTERVAL, filled=True
    ),
    "vector_tiles": lambda m: m.vector_tiles(
        VectorTileSource(tiles="https://tiles.example.org/{z}/{x}/{y}.pbf"),
        source_layer="roads",
    ),
    # The four that used to be drawn straight onto the widget with no layer recorded, and so could not be
    # addressed by id at all. They are described now, each through a drawer of its own: a basemap is a raster
    # style layer, terrain is a DEM source plus `setTerrain`, and the two deck.gl kinds are composed into the
    # page's one deck overlay.
    "basemap": lambda m: m.basemap("CartoDark"),
    "terrain": lambda m: m.terrain_tiles(),
    "point_cloud": lambda m: m.point_cloud([(4.9, 52.4, 10.0), (5.0, 52.2, 20.0)]),
    "model": lambda m: m.gltf("https://example.invalid/model.glb", 4.9, 52.4),
    # A UGRID mesh's faces drawn as a deck.gl PolygonLayer (#547), described like the other deck kinds.
    "mesh": lambda m: m.trimesh(_mesh()),
    "custom:maplibre": lambda m: m.add_layer({"id": "own", "type": "background"}),
}


def _kinds_recorded(build) -> list:
    """Return the kinds a builder call records on a fresh map.

    Args:
        build: A callable taking the map and calling one builder on it.

    Returns:
        The kind of every layer the call left in the figure, in draw order.
    """
    web_map = WebMap()
    build(web_map)
    return [layer.kind for layer in web_map.figure_spec.layers]


def _last_symbology(build):
    """Return the symbology of the last layer a builder call records.

    Args:
        build: A callable taking the map and calling one builder on it.

    Returns:
        The last layer's :class:`~digitalearth.base.spec.Symbology`.
    """
    web_map = WebMap()
    build(web_map)
    return list(web_map.figure_spec.layers)[-1].symbology


def _flat(expression):
    """Return every tuple nested anywhere in a recorded MapLibre expression.

    Args:
        expression: The recorded expression.

    Returns:
        The tuples, outermost first.
    """
    if not isinstance(expression, tuple):
        return []
    return [expression, *(found for part in expression for found in _flat(part))]


def _paint(build, key: str):
    """Return one MapLibre paint value off the last layer a builder call records.

    Args:
        build: A callable taking the map and calling one builder on it.
        key: The MapLibre paint property to read.

    Returns:
        The recorded value, which is a constant for a channel set from a keyword and a MapLibre expression
        (a list) for one driven by a column.
    """
    return _last_symbology(build).props["paint"][key]


class TestTheDeclaration:
    """The row itself: whose it is, what type it is, and what it costs to read."""

    def test_the_declaration_is_this_backend(self):
        """The row is named as `quickmap(backend=...)` spells it."""
        assert CAPABILITIES.backend == "web", CAPABILITIES.backend

    def test_the_declaration_is_a_capabilities_value(self):
        """The shared type, so one support matrix can be built from every tier's row."""
        assert isinstance(CAPABILITIES, Capabilities), type(CAPABILITIES)

    def test_the_declaration_loads_without_maplibre(self):
        """A dispatcher reads every tier's row before it decides which backend to build.

        Test scenario:
            Run in a subprocess, because this session has MapLibre imported already — asking `sys.modules`
            in-process would answer about the test run rather than about the import. This test only means
            something in the web environment, where MapLibre *is* installed and so *could* be pulled in;
            the module-level `importorskip` is what keeps it from passing vacuously elsewhere.
        """
        code = (
            "import sys; from digitalearth.web.capabilities import CAPABILITIES;"
            "print('maplibre' in sys.modules, CAPABILITIES.backend)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip() == "False web", result.stdout or result.stderr

    def test_the_dispatcher_reads_the_declaration(self):
        """`api.BACKEND_CAPABILITIES["web"]` is derived from this row, and says what it always said."""
        from digitalearth.api import BACKEND_CAPABILITIES

        assert sorted(BACKEND_CAPABILITIES["web"]) == [
            "basemap",
            "colorbar",
            "crs",
        ], BACKEND_CAPABILITIES["web"]

    def test_a_dispatcher_refusal_carries_the_declared_reason(self):
        """A caller is told what the tier does instead of what they asked for."""
        from digitalearth import quickmap

        dem = _dem()
        with pytest.raises(ValueError, match="pans and zooms"):
            quickmap(dem, backend="web", domain="europe")

    def test_a_kind_refusal_carries_the_declared_reason(self):
        """The renderer refuses an unsupported kind with the tier's own sentence, not a new one.

        Test scenario:
            `vectors` is declared absent with "MapLibre has no arrow glyph; a u/v field is drawn on the
            static or interactive tier". Before #294 closed, the refusal said only that the kind was not
            drawn — true, and no help at all to a caller holding a figure written for another tier. (The
            `mesh` kind carried this role until #547 made the web tier draw a UGRID mesh's faces.)
        """
        with pytest.raises(KeyError, match="no arrow glyph"):
            drawer_for("vectors")

    def test_a_kind_the_tier_never_decided_about_carries_no_reason(self):
        """The other half: no declared reason, no invented one.

        Test scenario:
            `volume` is a registered kind this tier neither draws nor argued against, so `absent` says
            nothing about it. If the refusal appended a reason anyway it would be making one up — this is
            what stops the clause above from being unconditional text. It read `terrain` until terrain
            started being drawn from its description.
        """
        assert CAPABILITIES.reason("volume") is None, CAPABILITIES.absent
        with pytest.raises(KeyError) as refused:
            drawer_for("volume")
        assert "—" not in str(refused.value), str(refused.value)


class TestEveryDeclaredKindIsDrawn:
    """Hold `CAPABILITIES.kinds` against what the tier actually draws and describes."""

    def test_every_declared_kind_is_drawn_from_its_description(self):
        """A declared kind with nothing behind it is the capability lie this file exists to catch.

        Test scenario:
            One bucket now, and it is exhaustive: adding a kind to the declaration leaves it outside
            `DRAWN_KINDS`, and dropping a declaration leaves a drawn kind nothing declares. There is no
            second bucket of kinds drawn onto the widget without a description — the basemap, terrain,
            point-cloud and model builders were the last four, and each records a layer now, which is what
            makes them addressable by id — and none of kinds described but replayed from the queue, which
            contours were the last of (L3).
        """
        difference = sorted(set(DRAWN_KINDS).symmetric_difference(CAPABILITIES.kinds))
        assert difference == [], (
            f"{difference} are declared with nothing drawing them, or drawn without being declared"
        )

    def test_no_kind_is_listed_as_drawable_twice(self):
        """One kind, one drawer: a kind listed twice would be a table maintained in two minds."""
        repeated = sorted({kind for kind in DRAWN_KINDS if DRAWN_KINDS.count(kind) > 1})
        assert repeated == [], (
            f"{repeated} are claimed more than once by the drawer list"
        )

    def test_the_described_bucket_is_the_renderer_s_own_list(self):
        """`DESCRIBED_AND_DRAWN` names a builder per drawable kind, so none can go untested."""
        difference = sorted(set(DESCRIBED_AND_DRAWN).symmetric_difference(DRAWN_KINDS))
        assert difference == [], f"{difference} have no builder call to exercise them"

    @pytest.mark.parametrize("kind", sorted(DESCRIBED_AND_DRAWN))
    def test_a_builder_records_the_kind_the_renderer_draws(self, kind):
        """Calling the builder leaves a layer of exactly that kind behind.

        Args:
            kind: The declared kind under test.

        Test scenario:
            Read off what the builder records rather than off a table beside it, so a builder that stops
            recording its kind — or records another tier's spelling — fails here.
        """
        assert kind in _kinds_recorded(DESCRIBED_AND_DRAWN[kind]), kind

    @pytest.mark.parametrize("kind", sorted(DESCRIBED_AND_DRAWN))
    def test_a_builder_queues_exactly_one_entry_for_the_layer_it_records(self, kind):
        """One builder call, one queue entry, and it is the marker the renderer resolves.

        Args:
            kind: The declared kind under test.

        Test scenario:
            The other half of the check above. `capabilities.supports("terrain")` was `True` and
            `WebMap.terrain_tiles()` really did drape terrain, while no `LayerSpec` carried the kind — so the
            layer was on the page and addressable by nothing. A builder that queued its own closure *and*
            recorded a layer would draw the layer twice; one that recorded a layer and queued nothing would
            describe a layer the page never adds. Both fail here.
        """
        web_map = WebMap()
        DESCRIBED_AND_DRAWN[kind](web_map)
        queued = [type(entry).__name__ for entry in web_map._queued]
        assert queued == ["_Described"], queued


class TestEveryDeclaredChannelReachesTheLayer:
    """A channel this tier declares has to arrive somewhere a drawer can read it."""

    #: Channel -> (the builder call that sets it, the MapLibre paint/layout key it lands under, the value
    #: that was asked for). `tooltip` is the one channel recorded as an `Encoding` rather than as a
    #: MapLibre property, and is checked on its own below.
    CARRIED = {
        "color": (
            lambda m: m.points(_points(), color="#ff0000"),
            "circle-color",
            "#ff0000",
        ),
        "opacity": (lambda m: m.points(_points(), opacity=0.5), "circle-opacity", 0.5),
        "size": (lambda m: m.points(_points(), size=8.0), "circle-radius", 8.0),
        "width": (lambda m: m.lines(_lines(), width=3.0), "line-width", 3.0),
        "height": (
            lambda m: m.extrusion(_polygons(), height=42.0),
            "fill-extrusion-height",
            42.0,
        ),
    }

    def test_every_declared_channel_is_covered_here(self):
        """The table below has to name every channel the row claims, or a claim goes unchecked."""
        covered = set(self.CARRIED) | {"text", "tooltip"}
        difference = sorted(covered.symmetric_difference(CAPABILITIES.channels))
        assert difference == [], (
            f"{difference} are declared and unchecked, or checked and undeclared"
        )

    @pytest.mark.parametrize("channel", sorted(CARRIED))
    def test_a_channel_set_from_a_keyword_reaches_the_recorded_paint(self, channel):
        """What the caller asked for is what the layer records, under the MapLibre key that paints it.

        Args:
            channel: The declared channel under test.
        """
        build, key, asked = self.CARRIED[channel]
        assert _paint(build, key) == asked, (channel, key)

    def test_the_text_channel_reaches_the_layout(self):
        """A label's string is a layout property, not a paint one, so it is read from there."""
        layout = _last_symbology(lambda m: m.labels(_points(), "label")).props["layout"]
        assert layout["text-field"] == ("get", "label"), layout

    def test_the_tooltip_channel_reaches_the_layer_as_an_encoding(self):
        """The one channel held as an `Encoding`: it names fields rather than painting anything."""
        symbology = _last_symbology(lambda m: m.points(_points()).tooltip(["value"]))
        assert symbology.encoding("tooltip").resolve() == ("value",), (
            symbology.to_dict()
        )


class TestOnlyTheDataDrivenChannelsTakeAField:
    """`data_driven` is a second, narrower claim, and is checked separately from `channels`."""

    def test_a_data_driven_colour_is_an_expression_over_the_column(self):
        """A classified fill is a MapLibre expression reading the column, not a constant colour."""
        painted = _paint(
            lambda m: m.choropleth(
                _polygons(), column="value", scheme="quantiles", k=2
            ),
            "fill-color",
        )
        assert "value" in str(painted), painted

    def test_a_data_driven_height_is_an_expression_over_the_column(self):
        """`height="storeys"` extrudes each polygon by its own value."""
        painted = _paint(
            lambda m: m.extrusion(_polygons(), height="storeys"),
            "fill-extrusion-height",
        )
        assert painted == ("get", "storeys"), painted

    def test_a_data_driven_text_is_an_expression_over_the_column(self):
        """A label reads its string from the feature rather than repeating one constant."""
        layout = _last_symbology(lambda m: m.labels(_points(), "label")).props["layout"]
        assert layout["text-field"] == ("get", "label"), layout

    @pytest.mark.parametrize(
        ("build", "key"),
        [
            (lambda m: m.points(_points(), size_column="value"), "circle-radius"),
            (lambda m: m.lines(_lines(), width_column="value"), "line-width"),
        ],
        ids=["size", "width"],
    )
    def test_a_data_driven_magnitude_is_an_expression_over_the_column(self, build, key):
        """Size and width read the feature's own value, as colour does.

        Args:
            build: The builder call that binds the channel to a column.
            key: The MapLibre paint property it lands under.
        """
        assert ("get", "value") in _flat(_paint(build, key)), _paint(build, key)

    def test_a_channel_outside_data_driven_records_a_constant(self):
        """The narrower claim has to be narrower: opacity takes a number and nothing else.

        Test scenario:
            The recorded value has to *be a number*. Asking instead that it is not a `list` asked nothing:
            a description freezes every sequence to a tuple, so a data-driven expression recorded here is a
            tuple and was never a list (review M12). `data_driven` is a promise about *which* channels take
            a field, and a promise that cannot be broken is not one — so if opacity ever grew a column, the
            value stops being a number and this fails.
        """
        recorded = _paint(lambda m: m.points(_points(), opacity=0.5), "circle-opacity")
        assert "opacity" not in CAPABILITIES.data_driven, CAPABILITIES.data_driven
        assert isinstance(recorded, (int, float)), recorded


class TestTheSchemesAreTheSharedClassifiers:
    """Contract C4 — one `scheme`/`k` pair cuts the same classes here as on every other tier."""

    @pytest.mark.parametrize("scheme", sorted(CAPABILITIES.schemes - {"categorical"}))
    def test_every_declared_scheme_cuts_classes(self, scheme):
        """A scheme the shared classifier does not know would be a name nothing accepts.

        Args:
            scheme: The declared scheme under test.

        Test scenario:
            `Scale.breaks_of` is the one classifier every tier cuts with, and it raises for a name it does
            not know — so a typo, or a scheme borrowed from another library, fails here rather than on the
            caller's first classified map.
        """
        assert len(Scale.breaks_of(list(range(100)), scheme, 3)) >= 2, scheme

    def test_the_nominal_scheme_is_declared(self):
        """`categorical` is not a classifier scheme; it is the nominal path, and C4 pins its meaning."""
        assert "categorical" in CAPABILITIES.schemes, sorted(CAPABILITIES.schemes)

    def test_a_classified_layer_records_the_scheme_and_the_count(self):
        """C4's own shape: `scheme` + `k` reach the layer rather than being swallowed by `**kwargs`.

        Test scenario:
            `k=2` asks for two classes, so the key the builder recorded carries two colours and the three
            edges that bound them. A `k` that never reached the classifier would leave the tier's default
            of five.
        """
        legend = (
            WebMap()
            .choropleth(_polygons(), column="value", scheme="quantiles", k=2)
            .last_legend
        )
        assert len(legend["colors"]) == 2, legend
