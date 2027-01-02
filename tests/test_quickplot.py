"""Tests for T9.1 — quickplot/quickmap one-call entry points and module functions."""

import pathlib
import types

import pytest

import digitalearth
from digitalearth import api as qp
from digitalearth.base.spec import Encoding, Guide, LayerSpec, Scale, Symbology
from digitalearth.static import Map


def test_quickplot_returns_finished_map(dataset):
    """quickplot(dataset) returns a Map with one drawn layer and a colorbar."""
    m = digitalearth.quickplot(dataset, crs=dataset.epsg)
    assert isinstance(m, Map)
    assert len(m.layers) == 1
    assert len(m.fig.axes) == 2  # main axes + colorbar


def test_quickmap_kind_dispatch(dataset):
    """quickmap honours an explicit raster kind."""
    m = qp.quickmap(dataset, crs=dataset.epsg, kind="contourf")
    assert m.layers


def test_quickmap_saves_png(dataset, tmp_path):
    """The finished map can be saved to a PNG file."""
    m = qp.quickmap(dataset, crs=dataset.epsg)
    out = tmp_path / "quick.png"
    m.save(str(out))
    assert out.exists() and out.stat().st_size > 0


def test_quickmap_point_features():
    """A FeatureCollection of points is drawn as a marker map."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    m = qp.quickmap(fc, crs=fc.epsg)
    assert m.ax.collections


def test_quickmap_choropleth_polygons():
    """A polygon FeatureCollection with a column is drawn as a choropleth."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    fc["geometry"] = fc.geometry.buffer(500.0)
    m = qp.quickmap(fc, crs=fc.epsg, column="fid")
    assert m.ax.collections


def _zoned_polygons():
    """Buffered-point polygons carrying a nominal 'zone' column (three unordered classes)."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    fc["geometry"] = fc.geometry.buffer(500.0)
    fc["zone"] = [["urban", "rural", "park"][i % 3] for i in range(len(fc))]
    return fc


def test_quickmap_categorical_has_no_spurious_colorbar():
    """A categorical quickmap keys itself with a swatch legend, so no meaningless numeric colorbar is added.

    The mappable carries integer class codes; a colorbar over them would read -0.5, 0.5, 1.5 next to the swatch
    legend — the one-call api must skip it (M2), leaving a single axes.
    """
    fc = _zoned_polygons()
    m = qp.quickmap(fc, crs=fc.epsg, column="zone", scheme="categorical")
    assert len(m.fig.axes) == 1, (
        "categorical map must not gain a colorbar axes on top of its swatch legend"
    )
    assert m.layers[-1][0].category_legend is not None, (
        "the swatch legend is still the key"
    )


def test_module_choropleth_categorical_has_no_spurious_colorbar():
    """The module-level choropleth() helper (the _finish path) also skips the colorbar for a categorical fill."""
    fc = _zoned_polygons()
    m = qp.choropleth(fc, crs=fc.epsg, column="zone", scheme="categorical")
    assert len(m.fig.axes) == 1, (
        "the _finish path must skip the colorbar for a categorical fill too"
    )


def test_quickmap_records_the_categorical_key_on_the_layer():
    """The key a categorical fill gets is the layer's, on this backend as on the other three.

    Test scenario:
        The swatch legend the glyph draws for `scheme="categorical"` is pre-order-24 figure decoration: it
        cannot move with its layer, cannot go away with it, and `to_dict()` carries no note that a key was
        ever asked for. `quickmap` recorded a `Guide` for the same fill on the web and 3-D backends and
        nothing at all here, because `_add_static_key` called only `colorbar()` and swallowed the refusal a
        categorical scale answers with. It asks for the key the layer's scale calls for now, so all four
        agree about what `quickmap(colorbar=True)` leaves behind.
    """
    fc = _zoned_polygons()
    m = qp.quickmap(fc, crs=fc.epsg, column="zone", scheme="categorical")
    guide = m.get_layer(m.layer_ids[-1]).symbology.guide()
    assert guide is not None, "the categorical fill records no key at all"
    assert guide.show is True, guide
    drawn = m.ax.get_legend()
    assert drawn is not None, "the recorded key is not on the figure"
    assert {text.get_text() for text in drawn.get_texts()} == {
        "urban",
        "rural",
        "park",
    }, [text.get_text() for text in drawn.get_texts()]


def _legend_artists(canvas):
    """Return the matplotlib `Legend` artists on a map's axes.

    Args:
        canvas: The :class:`~digitalearth.static.Map`.

    Returns:
        Every `Legend` child of the axes — asked of the children rather than of ``get_legend()``, so a second
        one stacked beside the first would show up here instead of hiding behind the one it replaced.
    """
    return [
        child for child in canvas.ax.get_children() if type(child).__name__ == "Legend"
    ]


def test_quickmap_colorbar_false_takes_the_categorical_key_off():
    """`colorbar=False` asks for a map with no colour key, and must get one on this backend too.

    Test scenario:
        The other half of the M6 disagreement, one flag-value over. The glyph draws a swatch legend for
        `scheme="categorical"` whatever the flag says, and the matplotlib path only ever *added* a key — so
        `quickmap(colorbar=False)` returned a map with a legend on it and nothing in the description to say
        the caller had asked against it, while the interactive and 3-D paths both recorded
        `Guide(show=False)` and drew nothing.
    """
    fc = _zoned_polygons()
    m = qp.quickmap(
        fc, crs=fc.epsg, column="zone", scheme="categorical", colorbar=False
    )
    assert m.ax.get_legend() is None, "colorbar=False left a key on the picture"
    assert _legend_artists(m) == [], "colorbar=False left a legend artist behind"
    assert m.get_layer(m.layer_ids[-1]).symbology.guide() == Guide(show=False), (
        m.get_layer(m.layer_ids[-1]).symbology.guide()
    )
    assert len(m.fig.axes) == 1, "switching a key off must not add an axes"


def test_a_key_quickmap_switched_off_can_be_switched_back_on():
    """Taking the key off is a recorded decision, not a one-way removal.

    Test scenario:
        `Guide(show=False)` is how the shared vocabulary spells "there is a key here and it is not drawn",
        which is exactly what lets a switcher offer it back. A removal that could not be undone would be a
        new defect in place of the one it fixed.
    """
    fc = _zoned_polygons()
    m = qp.quickmap(
        fc, crs=fc.epsg, column="zone", scheme="categorical", colorbar=False
    )
    assert _legend_artists(m) == [], "the key should start off"
    m.legend(title="Zones")
    guide = m.get_layer(m.layer_ids[-1]).symbology.guide()
    assert guide == Guide(show=True, title="Zones"), guide
    back = m.ax.get_legend()
    assert back is not None, "the key did not come back"
    assert {text.get_text() for text in back.get_texts()} == {
        "urban",
        "rural",
        "park",
    }, [text.get_text() for text in back.get_texts()]
    assert len(_legend_artists(m)) == 1, "the key came back twice"
    assert len(m.fig.axes) == 1, "bringing the key back must not add an axes"


def test_quickmap_colorbar_false_records_the_bar_switched_off_too():
    """A continuous layer's key is recorded switched off as well, so the two kinds agree.

    Test scenario:
        The picture was already right here — this tier's raster builder draws no bar of its own, so
        `colorbar=False` simply never added one. What was missing is the *record*: the description said
        nothing about a key at all, where the 3-D path recorded `Guide(show=False)` for the same call.
    """
    from pyramids.dataset import Dataset

    dem = Dataset.read_file("examples/data/acc4000.tif")
    m = qp.quickmap(dem, crs=dem.epsg, colorbar=False)
    assert m.get_layer(m.layer_ids[-1]).symbology.guide() == Guide(show=False), (
        m.get_layer(m.layer_ids[-1]).symbology.guide()
    )
    assert len(m.fig.axes) == 1, "colorbar=False must still add no colorbar axes"


def test_quickmap_graduated_still_gets_its_colorbar():
    """A non-categorical fill must still receive its aggregated colorbar (the M2 guard must not over-fire)."""
    fc = _zoned_polygons()
    m = qp.quickmap(fc, crs=fc.epsg, column="fid", scheme="quantiles", k=3)
    assert len(m.fig.axes) == 2, "a graduated numeric fill still carries a colorbar"


def test_quickmap_rejects_unsupported_type():
    """quickmap raises on an input type it cannot draw."""
    with pytest.raises(TypeError, match="cannot draw"):
        qp.quickmap("not data")


def test_quickmap_rejects_empty_features():
    """quickmap raises a clear error on an empty FeatureCollection (not silently treated as polygons)."""
    from pyramids.feature import FeatureCollection

    empty = FeatureCollection.read_file("tests/data/points.geojson").iloc[0:0]
    with pytest.raises(ValueError, match="empty FeatureCollection"):
        qp.quickmap(empty, crs=4326)


def _drawn_kinds(scene):
    """The kind of every layer on `scene`, in the order they were drawn.

    Args:
        scene: A built scene of any backend.

    Returns:
        The layer kinds, such as `["polygons"]`.
    """
    return [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]


class TestRowsWithNothingToDraw:
    """A row whose geometry is missing or empty is left out before the input is classified."""

    def test_clean_polygons_are_drawn_as_polygons(
        self, square_polygons, make_feature_collection
    ):
        """Two polygons and no column draw one outline layer.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            The case with nothing to leave out, which has to come through the same code unchanged.
        """
        drawn = qp.quickmap(make_feature_collection(list(square_polygons)), crs=4326)
        assert _drawn_kinds(drawn) == ["polygons"], _drawn_kinds(drawn)

    def test_an_empty_polygon_row_leaves_the_rest_polygons(
        self, square_polygons, make_feature_collection
    ):
        """`POLYGON EMPTY` beside a real polygon still draws a polygon layer.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            An empty geometry has a real `geom_type`, so it never changed the family; it must not
            start to.
        """
        from shapely import wkt

        rows = [square_polygons[0], wkt.loads("POLYGON EMPTY")]
        drawn = qp.quickmap(make_feature_collection(rows), crs=4326)
        assert _drawn_kinds(drawn) == ["polygons"], _drawn_kinds(drawn)

    def test_a_point_beside_a_polygon_is_still_drawn_as_markers(
        self, square_polygons, make_feature_collection
    ):
        """A collection whose geometry types really disagree keeps its marker map.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Leaving out the rows with nothing to draw must not change what a truly mixed collection
            draws: both rows here have a geometry, so nothing is left out.
        """
        from shapely.geometry import Point

        rows = [Point(0, 0), square_polygons[0]]
        drawn = qp.quickmap(make_feature_collection(rows), crs=4326)
        assert _drawn_kinds(drawn) == ["points"], _drawn_kinds(drawn)

    def test_a_null_row_among_polygons_leaves_them_polygons(
        self, square_polygons, make_feature_collection
    ):
        """Two polygons and one missing geometry draw a polygon layer, not a marker map.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            A missing geometry has no `geom_type`, so the collection read as mixed and was handed
            to `Map.points`, which drew the polygons as markers. The row is left out first, as the
            interactive and 3-D backends already do.
        """
        rows = [*square_polygons, None]
        drawn = qp.quickmap(make_feature_collection(rows), crs=4326)
        assert _drawn_kinds(drawn) == ["polygons"], _drawn_kinds(drawn)

    def test_a_null_row_does_not_turn_a_fill_column_into_a_point_refusal(
        self, square_polygons, make_feature_collection
    ):
        """A fill column on polygons with one missing geometry draws a choropleth.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Read as mixed, the collection took the marker branch, which refuses `column=` as having
            "no meaning for point input" — about a collection holding no point at all.
        """
        rows = [*square_polygons, None]
        drawn = qp.quickmap(
            make_feature_collection(rows),
            crs=4326,
            column="name",
            scheme="categorical",
        )
        assert _drawn_kinds(drawn) == ["choropleth"], _drawn_kinds(drawn)

    def test_a_collection_of_only_null_rows_is_refused_as_empty(
        self, make_feature_collection
    ):
        """When no row has a geometry there is nothing to draw, and the call says so.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Leaving out every row leaves an empty collection, which is refused by name. Before, the
            call returned a map with one marker layer and nothing on it.
        """
        nothing = make_feature_collection([None, None])
        with pytest.raises(ValueError, match="quickmap got an empty FeatureCollection"):
            qp.quickmap(nothing, crs=4326)


class TestLineFeaturesAreDrawnAsLines:
    """A line `FeatureCollection` reaches `Map.lines`; points and mixed input keep the marker map."""

    @pytest.fixture
    def reaches(self, make_feature_collection):
        """Two line features carrying a numeric `flow` column.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Returns:
            The line `FeatureCollection`.
        """
        from shapely.geometry import LineString

        return make_feature_collection(
            [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])],
            columns={"flow": [1.0, 2.0]},
        )

    def test_points_are_still_drawn_as_markers(self, make_feature_collection):
        """A point collection keeps its marker layer.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Routing lines to their own builder must leave the family next to them where it was.
        """
        from shapely.geometry import Point

        markers = make_feature_collection([Point(0, 0), Point(1, 1)])
        drawn = qp.quickmap(markers, crs=4326)
        assert _drawn_kinds(drawn) == ["points"], _drawn_kinds(drawn)

    def test_a_line_beside_a_point_is_still_drawn_as_markers(
        self, make_feature_collection
    ):
        """A collection holding a line and a point keeps the marker map it has always drawn.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Only a collection of nothing but lines is a line layer; a mixed one is not split.
        """
        from shapely.geometry import LineString, Point

        mixed = make_feature_collection([LineString([(0, 0), (5, 5)]), Point(1, 1)])
        drawn = qp.quickmap(mixed, crs=4326)
        assert _drawn_kinds(drawn) == ["points"], _drawn_kinds(drawn)

    def test_lines_are_drawn_as_one_line_layer(self, reaches):
        """Two line features draw one `lines` layer, not a scatter of their vertices.

        Args:
            reaches: The line fixture.

        Test scenario:
            The line family used to share the marker branch with points, so a river network came
            out as dots. The artist is checked as well as the recorded kind, because the kind alone
            would not show what reached the axes.
        """
        from matplotlib.collections import LineCollection

        drawn = qp.quickmap(reaches, crs=4326)
        assert _drawn_kinds(drawn) == ["lines"], _drawn_kinds(drawn)
        assert isinstance(drawn.artist(), LineCollection), (
            f"lines should draw a LineCollection, got {type(drawn.artist()).__name__}"
        )

    def test_a_column_colours_the_lines_and_brings_a_colorbar(self, reaches):
        """`column=` on line input colours the lines by it and keys them.

        Args:
            reaches: The line fixture.

        Test scenario:
            On the marker branch a column was refused as having "no meaning for point input".
            `Map.lines` takes one, so it is forwarded, and the layer then has a colour to explain:
            the figure gains the colorbar axes beside the map's own.
        """
        drawn = qp.quickmap(reaches, crs=4326, column="flow")
        assert _drawn_kinds(drawn) == ["lines"], _drawn_kinds(drawn)
        assert drawn.artist().get_array().tolist() == [1.0, 2.0], (
            f"the lines should carry the column's values: {drawn.artist().get_array()}"
        )
        assert len(drawn.fig.axes) == 2, (
            f"expected the map and its colorbar, got {len(drawn.fig.axes)} axes"
        )

    def test_lines_in_one_colour_get_no_colorbar(self, reaches):
        """Lines drawn without a column have nothing for a key to explain.

        Args:
            reaches: The line fixture.

        Test scenario:
            The default `colorbar=True` adds a key only where a layer is coloured by a value, so a
            plain line layer leaves the figure with its one axes and raises nothing.
        """
        drawn = qp.quickmap(reaches, crs=4326)
        assert len(drawn.fig.axes) == 1, (
            f"expected the map alone, got {len(drawn.fig.axes)} axes"
        )

    def test_a_null_row_among_lines_leaves_them_lines(self, make_feature_collection):
        """Lines with one missing geometry draw a line layer.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            The two rules meet here: the row with nothing to draw is left out, and what remains is
            a uniform line collection.
        """
        from shapely.geometry import LineString

        rows = [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)]), None]
        drawn = qp.quickmap(make_feature_collection(rows), crs=4326)
        assert _drawn_kinds(drawn) == ["lines"], _drawn_kinds(drawn)


def test_module_function_filled_contours(dataset):
    """The module-level contours builds a finished Map via the contourf kind."""
    m = qp.contours(dataset, crs=dataset.epsg, filled=True)
    assert m.layers


def test_module_function_grid_cells(dataset):
    """The module-level grid_cells builds a finished Map with a polygon layer."""
    m = qp.grid_cells(dataset, crs=dataset.epsg)
    assert m.layers


def test_quickmap_with_domain(dataset):
    """quickmap(domain=...) sets the axes extent from the named region."""
    m = qp.quickmap(dataset, crs=3857, domain="europe")
    assert m.ax.get_xlim()[1] > 1e6  # reprojected Europe bbox in metres


@pytest.mark.parametrize(
    ("basemap", "expected_args"),
    [(True, ()), ("CartoDark", ("CartoDark",))],
)
def test_interactive_basemap_branches_reach_the_tier(
    dataset, mocker, basemap, expected_args
):
    """``basemap=True`` asks for the tier's default; a named source is forwarded unchanged.

    Args:
        dataset: The raster to draw.
        mocker: Patches the basemap builder so no engine or network is needed.
        basemap: The spelling under test.
        expected_args: What the basemap builder must be called with.

    Test scenario:
        The two spellings take different branches — ``True`` means "the backend's default", a name means that
        source — and only one was covered. Reducing a named preset such as ``"Planet.NICFI"`` to the default
        would silently draw the wrong map, which is exactly the kind of failure that leaves no trace. Since the
        #268 split, a named provider reaches the tier through ``basemap``, not the URL-only ``tiles``.
    """
    interactive = pytest.importorskip("digitalearth.interactive")
    basemap_builder = mocker.patch.object(interactive.InteractiveMap, "basemap")
    mocker.patch.object(interactive.InteractiveMap, "field")
    qp.quickmap(dataset, backend="interactive", basemap=basemap)
    assert basemap_builder.call_args.args == expected_args, (
        f"basemap={basemap!r} must call basemap{expected_args}, got {basemap_builder.call_args!r}"
    )


@pytest.mark.parametrize(
    ("basemap", "expected_args"),
    [(True, ()), ("cartodark", ("cartodark",))],
)
def test_web_basemap_branches_reach_the_tier(dataset, mocker, basemap, expected_args):
    """``basemap=True`` asks for the web tier's default; a named provider is forwarded unchanged.

    Args:
        dataset: The raster to draw.
        mocker: Patches the basemap and raster builders so no engine or network is needed.
        basemap: The spelling under test.
        expected_args: What ``WebMap.basemap`` must be called with.

    Test scenario:
        The web dispatcher's two spellings used to share one line, so running either counted as covering
        both. They are different calls: ``True`` means "whatever the tier defaults to", a name means that
        provider, and collapsing a named provider to the default draws a different map with nothing to show
        for it. This is the web counterpart of the interactive check above.
    """
    web = pytest.importorskip("digitalearth.web")
    tiles = mocker.patch.object(web.WebMap, "basemap")
    mocker.patch.object(web.WebMap, "field")
    qp.quickplot(dataset, backend="web", basemap=basemap)
    assert tiles.call_args.args == expected_args, (
        f"basemap={basemap!r} must call basemap{expected_args}, got {tiles.call_args!r}"
    )


def test_quickmap_decorations_best_effort(dataset):
    """coastlines/basemap flags run without raising even if data/tiles are unreachable."""
    m = qp.quickmap(dataset, crs=3857, coastlines=True, basemap=True)
    assert m.layers  # the raster layer is drawn regardless of decoration availability


def test_quickmap_polygons_without_column_skips_colorbar():
    """A polygon FeatureCollection with no column draws outlines and skips the colorbar gracefully."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    fc["geometry"] = fc.geometry.buffer(500.0)
    m = qp.quickmap(fc, crs=fc.epsg)  # no column -> polygons (outline only)
    assert m.ax.collections


def test_an_empty_map_has_no_key_to_draw(dataset):
    """`_has_a_key_to_draw` is the question the four-clause colorbar condition was asking.

    Args:
        dataset: A raster to draw.

    Test scenario:
        Nothing drawn is the first of its three answers, and the one a bare `quickmap` reaches when every
        builder skipped. A drawn field is the other, so both arms are read here.
    """
    from digitalearth.api import _has_a_key_to_draw
    from digitalearth.static import Map

    with Map() as canvas:
        assert _has_a_key_to_draw(canvas) is False, "an empty map has nothing to key"
        canvas.field(dataset)
        assert _has_a_key_to_draw(canvas) is True, "a drawn field has a key"


def test_module_choropleth(dataset):
    """The module-level choropleth colours polygons by a column."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    fc["geometry"] = fc.geometry.buffer(500.0)
    m = qp.choropleth(fc, column="fid", crs=fc.epsg)
    assert m.ax.collections


def test_module_points():
    """The module-level points draws a point FeatureCollection."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    m = qp.points(fc, crs=fc.epsg)
    assert m.ax.collections


def test_quickmap_colorbar_false(dataset):
    """colorbar=False leaves the figure with a single axes (no colorbar axes)."""
    m = qp.quickmap(dataset, crs=dataset.epsg, colorbar=False)
    assert len(m.fig.axes) == 1


def test_quickmap_warns_on_decoration_failures(dataset, mocker):
    """When coastlines/basemap/colorbar fail for an expected reason, quickmap warns and still returns."""
    mocker.patch.object(Map, "coastlines", side_effect=ConnectionError("no net"))
    mocker.patch.object(Map, "basemap", side_effect=ConnectionError("no tiles"))
    mocker.patch.object(Map, "colorbar", side_effect=ValueError("bad mappable"))
    m = qp.quickmap(
        dataset, crs=dataset.epsg, coastlines=True, basemap=True, colorbar=True
    )
    assert m.layers


def test_module_grid_cells_warns_on_colorbar_failure(dataset, mocker):
    """grid_cells still returns a map when its colorbar fails for an expected reason."""
    mocker.patch.object(Map, "colorbar", side_effect=ValueError("bad mappable"))
    m = qp.grid_cells(dataset, crs=dataset.epsg)
    assert m.layers


class _FakeScene:
    """Minimal scene stand-in for _finish: the layers it keys, and a recording/raising ``colorbar()``.

    ``_has_a_key_to_draw`` reads the **description** since order 24 — which layers publish a colour encoding
    — rather than the last registered artist, so the stand-in answers that question instead of holding a
    ``layers`` list alone.
    """

    def __init__(
        self, keyed=(), raises=False, categorical=False, raises_when_drawn=False
    ):
        """Build the stand-in.

        Args:
            keyed: The ids of the layers that publish a colour encoding.
            raises: Whether ``colorbar()`` raises, to mimic an unmappable layer.
            categorical: Whether those layers are coloured by category, which is the case keyed by a swatch
                legend rather than by a bar.
            raises_when_drawn: Whether the key call raises only when ``visible=True`` — the engine's own
                failure, which the ``visible=False`` call never reaches because it draws nothing.
        """
        self._keyed = list(keyed)
        self.layers = [f"artist-{held}" for held in self._keyed]
        self._raises = raises
        self._raises_when_drawn = raises_when_drawn
        self._categorical = categorical
        self.colorbar_calls = 0
        self.legend_calls = 0
        #: Every key call this scene was given, as ``(method, visible)`` in order — so a test can say what
        #: the sequence was, not only how many calls it held.
        self.asked = []

    def _color_keyed(self):
        """Return the ids of the layers a key could explain."""
        return list(self._keyed)

    def get_layer(self, layer_id):
        """Return a description carrying the colour encoding this stand-in claims for ``layer_id``.

        Args:
            layer_id: The layer to describe.

        Returns:
            A `LayerSpec` whose colour is driven by a field, through a categorical or a continuous scale.
        """
        scale = (
            Scale.categorical(["a", "b"], ["#f00", "#00f"])
            if self._categorical
            else Scale.from_limits(0.0, 1.0)
        )
        return LayerSpec(
            layer_id,
            "raster",
            symbology=Symbology(
                encodings={"color": Encoding.by_field("color", "v", scale=scale)}
            ),
        )

    def colorbar(self, *, visible=True):
        """Record the call and its flag (and optionally raise to mimic an unmappable layer).

        Args:
            visible: Whether the key is drawn, which `quickmap` passes through from its own ``colorbar=``.
        """
        self.colorbar_calls += 1
        self.asked.append(("colorbar", visible))
        if self._raises or (self._raises_when_drawn and visible):
            raise ValueError("nothing mappable to colorbar")

    def legend(self, *, visible=True):
        """Record the call and its flag — the key a categorical fill is explained by on every tier.

        Args:
            visible: Whether the key is drawn.
        """
        self.legend_calls += 1
        self.asked.append(("legend", visible))
        if self._raises or (self._raises_when_drawn and visible):
            raise ValueError("nothing mappable to legend")


class TestTheKeyIsAskedForEitherWay:
    """`_add_static_key` carries the caller's flag through, as `_add_3d_key` does.

    The flag decides whether the key is *drawn*, never whether the layer is resolved or the decision is
    recorded — the "validate before honouring visible=False" rule the four tiers share. Reading it as "skip
    the call entirely" is what left this backend's categorical fill keyed against the caller's wish.

    Switching a key off is **one** call since #350, and that is the point of asserting the sequence instead
    of a count — it went red and said so when the collapse landed. A categorical glyph's own swatch legend
    is now adopted as the layer's guide (`Renderer._adopt_glyph_legend`), so `ask(visible=False)` both
    records the decision and takes that legend off; the take-over call that used to draw the key first,
    only to switch it off second, is gone with the gap that forced it.
    """

    def test_the_bar_is_asked_for_with_the_flag_it_was_given(self):
        """A continuous layer's key goes through `colorbar()`, ending on the caller's flag.

        Test scenario:
            Both values, because a helper that only ever passed `True` would look correct against a test
            that checked the `True` case alone.
        """
        shown = _FakeScene(keyed=["layer"])
        qp._add_static_key(shown, visible=True)
        assert shown.asked == [("colorbar", True)], shown.asked

        hidden = _FakeScene(keyed=["layer"])
        qp._add_static_key(hidden, visible=False)
        assert hidden.asked == [("colorbar", False)], hidden.asked

    def test_the_swatch_legend_is_asked_for_the_same_way(self):
        """And a categorical layer's goes through `legend()`, by the same two steps.

        Test scenario:
            The branch and the flag are independent: which key it is, is the layer's property; whether it is
            drawn is the caller's. A fix to one arm must not leave the other spelling `visible=True`.
        """
        shown = _FakeScene(keyed=["zone"], categorical=True)
        qp._add_static_key(shown, visible=True)
        assert shown.asked == [("legend", True)], shown.asked

        hidden = _FakeScene(keyed=["zone"], categorical=True)
        qp._add_static_key(hidden, visible=False)
        assert hidden.asked == [("legend", False)], hidden.asked

    @pytest.mark.parametrize(
        ("categorical", "kind"), [(False, "colorbar"), (True, "legend")]
    )
    def test_visible_false_is_one_call_that_cannot_fail_at_the_engine(
        self, categorical, kind
    ):
        """`visible=False` records the decision in a single call the engine is never reached by (#350).

        Args:
            categorical: Whether the keyed layer is coloured by category.
            kind: The method that layer's key goes through.

        Test scenario:
            The take-over draw that used to come first — and whose engine failure review N1 had to tolerate
            separately so it could not cost the `Guide(show=False)` record — is gone: the glyph's own legend
            is the layer's guide now, so one `ask(visible=False)` both records and takes it off. That call
            draws nothing, so a scene whose draw raises (`raises_when_drawn`) never reaches the engine and the
            decision is recorded all the same. Both kinds are parametrised because which key it is, is the
            layer's property.
        """
        scene = _FakeScene(
            keyed=["zone"], categorical=categorical, raises_when_drawn=True
        )
        qp._add_static_key(scene, visible=False)
        assert scene.asked == [(kind, False)], (
            f"visible=False should be one call that records the decision; got {scene.asked}"
        )

    @pytest.mark.parametrize(
        ("categorical", "kind"), [(False, "colorbar"), (True, "legend")]
    )
    def test_an_engine_refusal_on_a_shown_key_is_tolerated(self, categorical, kind):
        """A shown key whose engine refuses is swallowed, so a one-call map still builds.

        Args:
            categorical: Whether the keyed layer is coloured by category.
            kind: The method that layer's key goes through.

        Test scenario:
            `visible=True` is the one call that reaches `colorbar_legend`/`disjoint_legend`, so it is the one
            an engine failure comes out of; `_add_static_key` wraps it in `except UNMAPPABLE` so a layer with
            nothing mappable does not take the whole `quickmap` down. The call is still made and recorded.
        """
        scene = _FakeScene(keyed=["zone"], categorical=categorical, raises=True)
        qp._add_static_key(scene, visible=True)
        assert scene.asked == [(kind, True)], (
            f"a shown key should be asked for once and its refusal tolerated; got {scene.asked}"
        )


class _FakeInteractiveScene:
    """Minimal ``InteractiveMap`` stand-in for `_add_interactive_key`.

    Answers the three questions the helper asks — which layers can be explained, which one it keys, and
    what that layer's colour looks like — and records the key call it is given. A stand-in rather than a
    real map because the arm under test is what happens when the tier's own `colorbar`/`legend` *fails*,
    which a working tier does not do; the same trade ``tests/test_add_web_legend.py`` makes, and the reason
    both run in the default ``dev`` environment with no HoloViz extra installed.

    Args:
        categorical: Whether the keyed layer is coloured by category, which is keyed by a legend.
        raises: What the key call raises instead of recording, or ``None`` to record.
    """

    def __init__(self, *, categorical=False, raises=None):
        self._categorical = categorical
        self._raises = raises
        #: Every key call this scene was given, as ``(method, layer_id, visible)`` in order.
        self.asked = []

    def _guidable(self):
        """Return the ids of the layers whose colour varies with their data."""
        return ["flow"]

    def _guided_layer(self, method, layer_id):
        """Return the layer the key describes, as the tier resolves it.

        Args:
            method: The caller's name, for the refusal this stand-in never gives.
            layer_id: The caller's id, always ``None`` from this helper.

        Returns:
            The one layer this stand-in holds.
        """
        return "flow"

    def get_layer(self, layer_id):
        """Return a description whose colour is driven through a categorical or a continuous scale.

        Args:
            layer_id: The layer to describe.

        Returns:
            A `LayerSpec` carrying that colour encoding.
        """
        scale = (
            Scale.categorical(["a", "b"], ["#f00", "#00f"])
            if self._categorical
            else Scale.from_limits(0.0, 1.0)
        )
        return LayerSpec(
            layer_id,
            "raster",
            symbology=Symbology(
                encodings={"color": Encoding.by_field("color", "v", scale=scale)}
            ),
        )

    def colorbar(self, layer_id, *, visible=True):
        """Record the bar call, or raise what this stand-in was built with.

        Args:
            layer_id: The layer being keyed.
            visible: Whether the key is drawn.
        """
        self.asked.append(("colorbar", layer_id, visible))
        if self._raises is not None:
            raise self._raises

    def legend(self, layer_id, *, visible=True):
        """Record the swatch call, or raise what this stand-in was built with.

        Args:
            layer_id: The layer being keyed.
            visible: Whether the key is drawn.
        """
        self.asked.append(("legend", layer_id, visible))
        if self._raises is not None:
            raise self._raises


class TestAnInteractiveKeyThatFailsIsSkippedNotRaised:
    """`_add_interactive_key` tolerates a layer it cannot key, and only that.

    ``quickplot``'s ``colorbar=`` default asks for a key *if there is one to draw*, so a tier that refuses
    the one layer it resolved must not take the whole one-call map down with it — the same line
    :func:`~digitalearth.api._add_static_key` and :func:`~digitalearth.api._add_web_legend` hold. The
    tolerance is bounded by :data:`~digitalearth.api.UNMAPPABLE`: anything else is a defect, not an
    unkeyable layer, and has to reach the caller.
    """

    def test_a_refused_key_is_warned_about_and_the_call_still_returns(self, caplog):
        """The map comes back and the warning names the key that was skipped.

        Args:
            caplog: pytest's capture of the stdlib logger `api` warns through.
        """
        import logging

        scene = _FakeInteractiveScene(raises=ValueError("nothing mappable to colorbar"))
        with caplog.at_level(logging.WARNING, logger="digitalearth.api"):
            assert qp._add_interactive_key(scene, visible=True) is None, (
                "the helper returns nothing; the map is the caller's own"
            )
        assert scene.asked == [("colorbar", "flow", True)], scene.asked
        assert "quickplot: colorbar skipped" in caplog.text, (
            f"the skip was not announced: {caplog.text!r}"
        )

    def test_a_failure_that_is_not_an_unkeyable_layer_reaches_the_caller(self):
        """A `KeyError` is a defect in the tier, not a layer with no key, so it propagates.

        Test scenario:
            The counterpart of the tolerance above, and why the `except` names three types rather than
            `Exception`: swallowing everything would turn a renamed method or a broken install into a map
            that silently carries no key, which is the failure mode `quickmap` is least able to explain.
        """
        scene = _FakeInteractiveScene(raises=KeyError("flow"))
        with pytest.raises(KeyError):
            qp._add_interactive_key(scene, visible=True)


class TestFinish:
    """Tests for api._finish (PA-5)."""

    def test_adds_colorbar_when_requested_and_layers_present(self):
        """_finish draws a colorbar when colorbar=True and a layer exists.

        Test scenario:
            A scene with one layer and colorbar=True gets exactly one colorbar() call.
        """
        scene = _FakeScene(keyed=["layer"])
        out = qp._finish(scene, colorbar=True)
        assert scene.colorbar_calls == 1, (
            f"expected one colorbar call, got {scene.colorbar_calls}"
        )
        assert out is scene, "the same scene must be returned"

    def test_skips_colorbar_when_disabled(self):
        """_finish never draws a colorbar when colorbar=False.

        Test scenario:
            Even with layers present, colorbar=False suppresses the colorbar() call.
        """
        scene = _FakeScene(keyed=["layer"])
        out = qp._finish(scene, colorbar=False)
        assert scene.colorbar_calls == 0, "colorbar must not be drawn when disabled"
        assert out is scene, "the same scene must be returned"

    def test_skips_the_key_when_nothing_is_coloured_by_a_value(self):
        """_finish keys nothing when no layer publishes a colour at all.

        Test scenario:
            An empty scene with colorbar=True draws neither kind of key — the one case where "add a key if
            there is one to draw" has nothing to add.
        """
        scene = _FakeScene(keyed=[])
        out = qp._finish(scene, colorbar=True)
        assert (scene.colorbar_calls, scene.legend_calls) == (0, 0), (
            "no key must be drawn without a keyed layer"
        )
        assert out is scene, "the same scene must be returned"

    def test_a_categorical_fill_is_keyed_by_a_legend_rather_than_by_a_bar(self):
        """The branch the 3-D path already had: which key is the layer's property, not the flag's.

        Test scenario:
            A bar over a categorical fill would read the class codes cleopatra assigned rather than the
            class names, which is why `Map.colorbar` refuses it. `_add_static_key` used to call only
            `colorbar()` and swallow that refusal, so the one backend `quickmap` reaches without an extra
            recorded no key at all while the web and 3-D paths recorded one.
        """
        categorical = _FakeScene(keyed=["zone"], categorical=True)
        qp._finish(categorical, colorbar=True)
        assert (categorical.colorbar_calls, categorical.legend_calls) == (0, 1), (
            "a categorical fill is keyed by a legend, not by a bar"
        )

    def test_swallows_colorbar_exception(self):
        """_finish swallows an exception from colorbar() (outline-only/unmappable layer).

        Test scenario:
            colorbar() raising must not propagate; the scene is still returned.
        """
        scene = _FakeScene(keyed=["layer"], raises=True)
        out = qp._finish(scene, colorbar=True)
        assert scene.colorbar_calls == 1, "colorbar() should have been attempted once"
        assert out is scene, "the scene must be returned despite the swallowed error"


class TestBackendCapabilityRefusal:
    """C11 — ``quickmap`` refuses a parameter the chosen backend cannot honour, instead of dropping it.

    The four backends are not the same map. Only the matplotlib one has a fixed extent to set, only the 2-D
    ones have a display CRS or a coastline layer, and the web tier keys itself with a legend rather than a
    colorbar. ``quickmap`` used to take every keyword for every backend and quietly discard the ones that did
    not apply, so ``quickmap(ds, backend="web", domain="europe")`` returned a world map with no hint that the
    domain had gone nowhere. Each such parameter is now checked against
    :data:`digitalearth.api.BACKEND_CAPABILITIES` and refused by name.

    These tests deliberately do not build a scene where they can avoid it: the refusal happens before the
    backend is imported, which is what lets them run without the ``3d``/``web``/``interactive`` extras.
    """

    @pytest.mark.parametrize(
        ("backend", "parameter", "value"),
        [
            ("3d", "coastlines", True),
            ("3d", "kind", "contourf"),
            ("web", "domain", "europe"),
            ("web", "coastlines", True),
            ("web", "kind", "contourf"),
            ("interactive", "domain", "europe"),
        ],
    )
    def test_an_unsupported_parameter_names_itself_and_the_backend(
        self, dataset, backend, parameter, value
    ):
        """Every unsupported (backend, parameter) pair raises a ValueError naming both.

        Args:
            dataset: The raster to draw (never actually drawn — the refusal comes first).
            backend: The backend that cannot honour the parameter.
            parameter: The parameter it cannot honour.
            value: A value that genuinely requests something.

        Test scenario:
            A caller who gets a plain map back has no way to tell a dropped argument from one that had no
            visible effect. The message has to carry both halves so they know which one to change.
        """
        with pytest.raises(ValueError) as raised:
            qp.quickmap(dataset, backend=backend, **{parameter: value})
        message = str(raised.value)
        assert f"{parameter}= is not supported" in message, (
            f"the error must name the parameter, got {message!r}"
        )
        assert f"backend={backend!r}" in message, (
            f"the error must name the backend, got {message!r}"
        )

    @pytest.mark.parametrize(
        ("backend", "parameter"),
        [
            ("3d", "coastlines"),
            ("3d", "kind"),
            ("web", "coastlines"),
            ("web", "kind"),
            ("web", "colorbar"),
        ],
    )
    def test_a_parameter_that_asks_for_nothing_is_not_a_dropped_request(
        self, dataset, backend, parameter, mocker
    ):
        """``domain=None`` / ``coastlines=False`` pass anywhere: nothing was requested, so nothing was lost.

        Args:
            dataset: The raster to draw.
            backend: The backend that cannot honour the parameter.
            parameter: The parameter, passed at its inert value.
            mocker: Stubs the backend builder so no optional extra is needed.

        Test scenario:
            The rule is about *dropped requests*, not about the presence of a keyword. Refusing an explicit
            ``coastlines=False`` on the web tier would be pedantry — there were no coastlines to lose — and
            would break callers who pass one kwargs dict through to whichever backend they picked.

            ``colorbar=False`` is the same shape and was refused anyway until review L9. It is no longer a
            special case at all: since #254 the web tier honours ``colorbar=`` in both directions, building
            its key through ``WebMap.legend``, so neither value is a dropped request there.
        """
        builder = mocker.patch.object(
            qp, "_quickmap_3d" if backend == "3d" else "_quickmap_web"
        )
        inert = {
            "domain": None,
            "coastlines": False,
            "basemap": False,
            "kind": "auto",
            "colorbar": False,
        }[parameter]
        qp.quickmap(dataset, backend=backend, **{parameter: inert})
        assert builder.called, (
            "an inert value must not stop the call reaching the backend"
        )

    def test_an_unset_parameter_is_never_refused(self, dataset, mocker):
        """A backend is not refused a parameter its caller never named.

        Args:
            dataset: The raster to draw.
            mocker: Stubs the 3-D builder so pyvista is not needed.

        Test scenario:
            ``crs`` and ``colorbar`` carry real defaults (``3857`` and ``True``), so the default value cannot
            double as "not passed". Without a separate sentinel, the plainest call there is —
            ``quickmap(ds, backend="3d")`` — would be refused for a CRS nobody asked for. ``colorbar``
            still needs the sentinel after L9: its inert value is ``False``, and its default is ``True``.
        """
        builder = mocker.patch.object(qp, "_quickmap_3d")
        qp.quickmap(dataset, backend="3d")
        assert builder.called, "a bare backend='3d' call must not be refused"

    def test_the_refusal_precedes_building_anything(self, dataset, mocker):
        """Nothing is constructed before the check, so a refused call leaks no figure or plotter.

        Args:
            dataset: The raster to draw.
            mocker: Watches the 3-D backend builder.

        Test scenario:
            A ``Scene3D`` opens a VTK render window in its constructor and a ``Map`` opens a matplotlib
            figure. Checking first is what keeps every rejected call free of a resource nobody will close.
        """
        three_d = mocker.patch.object(qp, "_quickmap_3d")
        with pytest.raises(ValueError, match="kind="):
            qp.quickmap(dataset, backend="3d", kind="contourf")
        assert not three_d.called, "a refused call must not reach the backend builder"

    def test_a_crs_is_forwarded_to_the_3d_backend(self, dataset, mocker):
        """The 3-D tier has a display CRS, so ``crs=`` reaches its builder instead of being refused (#291).

        Args:
            dataset: The raster to draw.
            mocker: Replaces the 3-D backend builder with a recorder.
        """
        three_d = mocker.patch.object(qp, "_quickmap_3d")
        qp.quickmap(dataset, backend="3d", crs=4326)
        assert three_d.call_args.kwargs["crs"] == 4326, three_d.call_args

    def test_every_backend_has_a_capability_entry(self):
        """The dispatcher and the capability table name the same backends.

        Test scenario:
            The table is what the unknown-backend check now reads, so a backend added to one and not the
            other would either be unreachable or escape the parameter check entirely.
        """
        assert set(qp.BACKEND_CAPABILITIES) == {
            "static",
            "interactive",
            "3d",
            "web",
        }, f"unexpected backend set: {sorted(qp.BACKEND_CAPABILITIES)}"

    def test_an_unknown_backend_still_names_the_real_ones(self, dataset):
        """An unrecognised backend raises before the capability lookup, listing the four that exist.

        Args:
            dataset: The raster to draw.

        Test scenario:
            Routing the unknown-backend check through the capability table must not turn a clear error into
            a ``KeyError`` from inside the refusal helper.
        """
        with pytest.raises(ValueError, match="unknown backend"):
            qp.quickmap(dataset, backend="opengl")

    def test_the_not_passed_sentinel_reads_as_unset(self):
        """The "not passed" sentinel spells itself ``<unset>`` wherever a default is rendered.

        Test scenario:
            ``help(quickmap)``, the rendered signature and every IDE hint print a default with ``repr``.
            Without a spelling of its own the sentinel shows as ``<digitalearth.api._Unset object at
            0x...>``, which reads as an implementation leak rather than as "leave this one alone".
        """
        import inspect

        rendered = str(inspect.signature(qp.quickmap))
        assert repr(qp._UNSET) == "<unset>", (
            f"the sentinel must spell itself <unset>, got {qp._UNSET!r}"
        )
        assert "<unset>" in rendered, (
            f"the rendered signature must show <unset> for a sentinel default, got {rendered!r}"
        )

    def test_matplotlib_honours_all_four(self, dataset):
        """The default backend takes every checked parameter, exactly as it did before.

        Args:
            dataset: The raster to draw.

        Test scenario:
            C11 is about the tiers that *cannot* honour a parameter. The static tier can honour all four, so
            the guard must be invisible to it — this is the regression that would catch an over-fire.
        """
        m = qp.quickmap(
            dataset, crs=3857, domain="europe", coastlines=False, colorbar=False
        )
        assert len(m.fig.axes) == 1, (
            "colorbar=False must still suppress the colorbar axes"
        )
        assert m.layers, "the data layer must still be drawn"

    def test_web_receives_the_crs_it_was_given(self, dataset, mocker):
        """``crs=`` is forwarded to the web tier rather than dropped — it has one, and validates it.

        Args:
            dataset: The raster to draw.
            mocker: Stubs ``_quickmap_web`` so the ``web`` extra is not needed.

        Test scenario:
            The web tier carries its own ``crs`` and refuses anything but 4326, explaining why inline data
            can only be placed in lon/lat. Forwarding lets that tier answer; dropping the argument here, as
            the old code did, was exactly the silent failure C11 exists to remove.
        """
        forward = mocker.patch.object(qp, "_quickmap_web")
        qp.quickmap(dataset, backend="web", crs=4326)
        assert forward.call_args.kwargs["crs"] == 4326, (
            f"crs must reach the web builder, got {forward.call_args!r}"
        )


class TestTheRefusalNamesWhatTheCallerWrote:
    """Round-2 review L3/L4/L5 and M19 — a refusal must name a keyword the caller can actually act on."""

    def test_an_array_domain_is_refused_by_name_not_by_numpy(self):
        """A bbox handed over as an ndarray gets this module's message, not numpy's ambiguity error.

        Test scenario:
            ``_INERT`` was consulted with ``==``, so ``value == None`` on an array returned an *array* and
            the ``if`` over it raised "The truth value of an array with more than one element is
            ambiguous" — from inside the guard whose whole job is to name the offending parameter (L3).
        """
        import numpy as np

        domain = np.array([0.0, 0.0, 1.0, 1.0])
        with pytest.raises(
            ValueError, match=r"domain= is not supported by backend='web'"
        ):
            qp._reject_unsupported("web", domain=domain, crs=qp._UNSET)

    @pytest.mark.parametrize(
        ("backend", "kwargs"),
        [("3d", {"kind": 0}), ("web", {"coastlines": 0})],
    )
    def test_a_numeric_zero_is_not_the_inert_false(self, backend, kwargs):
        """``0 == False`` is ``True`` in Python, but ``kind=0`` is a value the caller typed.

        Args:
            backend: The tier that cannot honour the keyword.
            kwargs: The keyword, written as the number zero.

        Test scenario:
            The inert check means *identity* with the "asks for nothing" value, not equality with it, or a
            caller who passes a number through a shared kwargs dict is told nothing was dropped when it
            was (L4).
        """
        name = next(iter(kwargs))
        with pytest.raises(ValueError, match=rf"{name}= is not supported"):
            qp._reject_unsupported(backend, crs=qp._UNSET, **kwargs)

    @pytest.mark.parametrize("backend", ["web", "3d"])
    def test_a_module_wrapper_names_itself_not_the_kind_it_injected(
        self, dataset, backend
    ):
        """``field(ds, backend="web")`` must not tell the caller to drop a keyword they never wrote.

        Args:
            dataset: The raster to draw.
            backend: A tier with no renderer selector.

        Test scenario:
            The wrapper *is* the ``kind``: it injects ``kind="imshow"`` itself. The generic refusal then
            said "drop the argument", naming a parameter that does not appear in the caller's source (L5).
        """
        with pytest.raises(ValueError) as excinfo:
            qp.field(dataset, backend=backend)
        message = str(excinfo.value)
        assert message.startswith("field()"), message
        assert f"backend={backend!r}" in message, message
        assert "kind=" not in message, (
            f"the message must not name the injected keyword: {message}"
        )

    def test_a_kind_and_the_keyword_it_implies_cannot_both_be_given(self, dataset):
        """``kind="contourf"`` *is* ``filled=True``, so naming both is a contradiction, not a style option.

        Args:
            dataset: The raster to draw.

        Test scenario:
            Both kind tables inject `filled=`, and the two drawers splatted the injection beside the caller's
            keywords — so the collision was Python's, naming `RasterMixin.contours()`, a private mixin the
            caller never wrote, and never saying that the kind already meant it (R2-L4). The refusal names the
            kind, what it draws with, and the kind that means what was asked for instead.
        """
        # `dataset.epsg` is a pyramids property, read above the block: a raise from *it* would satisfy
        # the block and leave the refusal under test unreached.
        epsg = dataset.epsg
        with pytest.raises(ValueError) as excinfo:
            qp.quickmap(dataset, crs=epsg, kind="contourf", filled=False)
        message = str(excinfo.value)
        assert "kind='contourf' is itself filled=True" in message, message
        assert "RasterMixin" not in message, (
            f"the refusal must not name a private mixin: {message}"
        )
        assert "kind='contour'" in message, (
            f"the refusal should name the kind that draws filled=False: {message}"
        )

    @pytest.mark.parametrize(
        "table", [qp._STATIC_RASTER_KINDS, qp._INTERACTIVE_RASTER_KINDS]
    )
    def test_both_kind_tables_refuse_the_contradiction_the_same_way(self, table):
        """The two tiers that take a ``kind`` answer one contradiction with one sentence.

        Args:
            table: The tier's kind table.

        Test scenario:
            Asked of the resolver rather than through a map, because the interactive tier's engine is in
            another environment and this refusal happens before anything is drawn — which is the point of
            resolving the kind in one shared place instead of once per drawer.
        """
        with pytest.raises(ValueError) as excinfo:
            qp._renderer_for(table, "contourf", {"filled": False}, "quickmap")
        assert "is itself filled=True" in str(excinfo.value), excinfo.value

    def test_a_kind_that_implies_nothing_still_takes_the_keyword(self, dataset):
        """The positive control: only a keyword the kind *settles* is a contradiction.

        Args:
            dataset: The raster to draw.

        Test scenario:
            `imshow` carries no keywords in either table, so `filled=` written beside it is a style option
            for the renderer to answer for — and a guard that refused any keyword named in any table would
            have taken this call away too. The refusal here comes from cleopatra, naming `filled`, which is
            the tier's own answer rather than this module's.
        """
        # Read above the block for the reason the test two above gives: `epsg` is a property.
        epsg = dataset.epsg
        with pytest.raises(ValueError) as excinfo:
            qp.quickmap(dataset, crs=epsg, kind="imshow", filled=False)
        message = str(excinfo.value)
        assert "contradicts it" not in message, (
            f"imshow implies no filled=, so this must not be refused as a contradiction: {message}"
        )
        assert "filled" in message, message

    def test_a_column_on_point_input_is_refused_by_name(self):
        """``quickmap(points, column=...)`` names the keyword instead of leaking cleopatra's error.

        Test scenario:
            The polygon branch pops ``column`` and draws a choropleth; the point branch forwarded it into
            ``Map.points``'s ``**opts``, where cleopatra answered with its own accepted-keyword list and
            never mentioned ``column`` (M19). ``Map.points`` has no fill column — it sizes markers by
            ``size_column`` — so the honest answer is a refusal that says so.
        """
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        # Read above the block: `epsg` is a pyramids property, so a raise from it would pass this test
        # with the `column=` refusal never reached.
        epsg = fc.epsg
        with pytest.raises(ValueError) as excinfo:
            qp.quickmap(fc, crs=epsg, column="fid")
        message = str(excinfo.value)
        assert "column='fid'" in message, message
        assert "size_column=" in message, message


class TestColumnOnPointsDiffersByTier:
    """Review L3 — ``column`` on point input is refused on matplotlib but *accepted* on web/interactive.

    Measured, not assumed: ``Map.points`` (matplotlib) has no ``column`` parameter — it sizes markers by
    ``size_column`` — so :func:`~digitalearth.api._draw` refuses ``column`` on points by name rather than
    let cleopatra answer with an opaque keyword error (review M19). But ``WebMap.points`` and
    ``InteractiveMap.points`` each *declare* a ``column`` keyword that colours the markers by that field,
    and have since before this wave (``e8f1d210``), so those tiers forward it. The DE-24 collapse did not
    (and must not) erase that deliberate per-tier difference — the ``quickmap`` façade lets a caller colour
    web/interactive point markers by a column, which matplotlib expresses differently. These pin the
    difference so the ``_quickmap_interactive``/``_quickmap_web`` docstrings that describe it cannot drift
    from it, and so a future change cannot quietly make one tier refuse what another accepts.

    The tier ``points`` builder is patched, so the marker *render* (which needs the web/interactive extra)
    is CI's job; what is pinned here is that ``column`` reaches it rather than being refused first.
    """

    @staticmethod
    def _points():
        """Return the shared point ``FeatureCollection`` fixture."""
        from pyramids.feature import FeatureCollection

        return FeatureCollection.read_file("tests/data/points.geojson")

    def test_web_forwards_a_point_column_to_its_marker_builder(self, mocker):
        """``quickmap(points, backend="web", column=...)`` forwards ``column`` into ``WebMap.points``.

        Args:
            mocker: Patches ``WebMap.points`` so the deck.gl render is not needed — only the routing is
                asserted.

        Test scenario:
            The matplotlib path refuses this exact call; the web path must instead colour the markers by
            the column, because ``WebMap.points`` takes one. A regression that added a matplotlib-style
            refusal to the shared path would take that capability away, and would go red here.
        """
        web = pytest.importorskip("digitalearth.web")
        points = mocker.patch.object(web.WebMap, "points")
        qp.quickmap(self._points(), backend="web", column="fid")
        assert points.called, "the web marker builder was not reached"
        assert points.call_args.kwargs.get("column") == "fid", (
            f"column must be forwarded to WebMap.points, got {points.call_args!r}"
        )

    def test_interactive_forwards_a_point_column_to_its_marker_builder(self, mocker):
        """``quickmap(points, backend="interactive", column=...)`` forwards it into ``InteractiveMap.points``.

        Args:
            mocker: Patches ``InteractiveMap.points`` so the HoloViz render is not needed.

        Test scenario:
            The interactive counterpart of the web check above and the mirror of the matplotlib refusal:
            this tier's ``points`` takes a ``column`` and colours by it, so the shared dispatch forwards
            rather than refuses.
        """
        interactive = pytest.importorskip("digitalearth.interactive")
        points = mocker.patch.object(interactive.InteractiveMap, "points")
        qp.quickmap(self._points(), backend="interactive", column="fid")
        assert points.called, "the interactive marker builder was not reached"
        assert points.call_args.kwargs.get("column") == "fid", (
            f"column must be forwarded to InteractiveMap.points, got {points.call_args!r}"
        )

    def test_the_2d_tier_docstrings_name_the_column_on_points_difference(self):
        """The web/interactive builder docstrings must state that ``column`` on points is *not* refused.

        Test scenario:
            The docstrings once claimed they dispatch "exactly like ``_draw``" / "mirroring ``_draw``",
            which overstates the equivalence: ``_draw`` refuses ``column`` on points and these tiers forward
            it (review L3). The prose must name that per-tier difference so the claim matches the measured
            behaviour the two tests above pin — this goes red on the pre-fix docstrings.
        """
        for builder in (qp._quickmap_interactive, qp._quickmap_web):
            doc = (builder.__doc__ or "").lower()
            assert "not refused" in doc, (
                f"{builder.__name__} must say column on points is not refused here: {doc!r}"
            )
            assert "size_column" in doc, (
                f"{builder.__name__} must contrast with Map.points' size_column: {doc!r}"
            )


def _two_variable_netcdf():
    """Build a NetCDF carrying two variables whose values differ, so the drawn one is identifiable.

    Returns:
        The pyramids ``NetCDF`` container with variables ``"t2m"`` (ones) and ``"tp"`` (twos).
    """
    import numpy as np
    from pyramids.dataset import GeoReference
    from pyramids.netcdf import NetCDF

    geo = GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326)
    nc = NetCDF.from_array(
        np.full((1, 6, 6), 1.0, dtype="float32"), geo_ref=geo, variable_name="t2m"
    )
    # add_variable copies variables out of another container rather than taking a name and an array.
    second = NetCDF.from_array(
        np.full((1, 6, 6), 2.0, dtype="float32"), geo_ref=geo, variable_name="tp"
    )
    nc.variables.add(second)
    return nc


def test_quickmap_variable_draws_the_named_variable():
    """``variable=`` draws the variable it names rather than the container's first one.

    Test scenario:
        The two variables hold different constants, so the drawn image's values say which was picked.
        Without ``variable=`` the extractor takes the first, which is what #499 had no way to override.
    """
    import numpy as np

    nc = _two_variable_netcdf()
    drawn = digitalearth.quickmap(nc, variable="tp", backend="matplotlib")
    values = np.unique(np.asarray(drawn.ax.images[0].get_array()).ravel()).tolist()
    assert values == [2.0], f"expected the 'tp' variable (twos), drew {values}"


def test_quickmap_variable_refuses_a_name_the_container_does_not_carry():
    """An unknown variable name is refused by name, listing what the container does carry."""
    nc = _two_variable_netcdf()
    with pytest.raises(ValueError, match="is not in this NetCDF"):
        digitalearth.quickmap(nc, variable="nope", backend="matplotlib")


def test_quickmap_variable_refuses_a_non_netcdf_input():
    """``variable=`` on an input with no variables to choose from is refused, not ignored."""
    import numpy as np

    grid = np.zeros((4, 4))
    with pytest.raises(ValueError, match="selects a NetCDF or MeshDataset variable"):
        digitalearth.quickmap(grid, variable="t2m", backend="matplotlib")


def test_quickmap_draws_a_pinned_netcdf_variable():
    """A pinned ``get_variable`` subset is drawable through quickmap, which #499 reported it was not."""
    pinned = _two_variable_netcdf().get_variable("t2m")
    assert isinstance(digitalearth.quickmap(pinned, backend="matplotlib"), Map)


def test_quickmap_draws_a_ugrid_mesh_on_the_static_tier(ugrid_mesh):
    """``quickmap`` draws a MeshDataset, shading each of the mesh's own faces (#499 gap 2).

    Test scenario:
        The drawn collection's values are read back: the quad's 10 appears on both of its fan triangles
        and the triangle keeps its 20, which is the mesh's own connectivity rather than a re-triangulation.
    """
    import numpy as np

    drawn = digitalearth.quickmap(ugrid_mesh("face"), backend="matplotlib")
    assert isinstance(drawn, Map)
    values = np.asarray(drawn.ax.collections[-1].get_array()).tolist()
    assert values == [10.0, 10.0, 20.0], (
        f"the mesh was not shaded on its own faces: {values}"
    )


def test_quickmap_draws_a_node_located_ugrid_mesh(ugrid_mesh):
    """A node-located mesh variable is drawn too, each triangle taking its nodes' mean."""
    drawn = digitalearth.quickmap(ugrid_mesh("node"), backend="matplotlib")
    assert isinstance(drawn, Map)


_NO_MESH_RENDER = sorted(set(qp.BACKEND_CAPABILITIES) - qp.MESH_BACKENDS)


@pytest.mark.skipif(
    not _NO_MESH_RENDER, reason="every backend now declares a mesh render"
)
@pytest.mark.parametrize("backend", _NO_MESH_RENDER or [None])
def test_quickmap_refuses_a_mesh_on_a_backend_with_no_mesh_render(backend, ugrid_mesh):
    """The three engine tiers state they cannot draw a mesh, and name the one that can.

    Args:
        backend: A backend with no triangular render.

    Test scenario:
        The refusal must arrive before a scene is built — an opened VTK plotter or a half-made figure left
        behind by a refusal is the defect this ordering avoids. It is also why the message is raised from
        ``quickmap`` rather than from inside the tier.
    """
    mesh = ugrid_mesh("face")
    with pytest.raises(TypeError, match="has no unstructured-mesh render"):
        digitalearth.quickmap(mesh, backend=backend)


def test_input_kind_calls_a_ugrid_dataset_a_mesh(ugrid_mesh):
    """The input gate classifies a MeshDataset as the ``mesh`` family the kind registry already names."""
    assert qp._input_kind(ugrid_mesh("face"), "quickmap") == "mesh"


def test_quickmap_variable_selects_a_mesh_variable(ugrid_mesh):
    """``variable=`` picks a mesh variable, not only a NetCDF one (review M4).

    Test scenario:
        A multi-variable mesh could previously only ever draw its first variable through the public entry
        point, although the extractor supported naming one — the same complaint #499 raised for NetCDF.
        The two variables hold different values, so the drawn one is identifiable.
    """
    import numpy as np

    mesh = ugrid_mesh("face", second=True)
    drawn = digitalearth.quickmap(mesh, variable="roughness", backend="matplotlib")
    values = np.asarray(drawn.ax.collections[-1].get_array()).tolist()
    assert values == [30.0, 30.0, 40.0], (
        f"expected the 'roughness' variable, drew {values}"
    )


def test_quickmap_band_selects_a_mesh_step(ugrid_mesh):
    """``band=`` picks the time step of a mesh variable instead of leaking into matplotlib (review M3)."""
    import numpy as np

    mesh = ugrid_mesh("face", steps=3)
    drawn = digitalearth.quickmap(mesh, band=3, backend="matplotlib")
    values = np.asarray(drawn.ax.collections[-1].get_array()).tolist()
    assert values == [210.0, 210.0, 220.0], f"expected step 3, drew {values}"


def test_quickmap_band_out_of_range_on_a_mesh_is_refused(ugrid_mesh):
    """An out-of-range step is refused by name, not as an artist-property error from matplotlib."""
    mesh = ugrid_mesh("face", steps=3)
    with pytest.raises(ValueError, match="out of range"):
        digitalearth.quickmap(mesh, band=9, backend="matplotlib")


@pytest.mark.parametrize("kind", ["tricontourf", "imshow", "nonsense"])
def test_quickmap_refuses_a_kind_the_mesh_render_cannot_honour(ugrid_mesh, kind):
    """A ``kind`` other than the mesh render is refused rather than silently ignored (review M2).

    Args:
        ugrid_mesh: Factory for the two-face mesh.
        kind: A renderer the mesh family does not offer.

    Test scenario:
        All three used to be accepted and drew tripcolor regardless — the one behaviour this api refuses
        to have anywhere else, where every other family routes ``kind`` through a renderer table.
    """
    mesh = ugrid_mesh("face")
    with pytest.raises(ValueError, match="not a renderer for a mesh"):
        digitalearth.quickmap(mesh, kind=kind, backend="matplotlib")


def _single_variable_netcdf():
    """Build a one-variable NetCDF container.

    Returns:
        The pyramids ``NetCDF`` carrying only ``"t2m"``.
    """
    import numpy as np
    from pyramids.dataset import GeoReference
    from pyramids.netcdf import NetCDF

    geo = GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326)
    return NetCDF.from_array(
        np.full((1, 6, 6), 1.0, dtype="float32"), geo_ref=geo, variable_name="t2m"
    )


def test_variable_naming_the_pinned_subsets_own_variable_is_a_no_op():
    """Naming the variable a pinned subset already is asks for what is in hand (review L2)."""
    pinned = _single_variable_netcdf().get_variable("t2m")
    assert qp._pinned_variable(pinned, "t2m") is pinned


def test_variable_naming_another_variable_on_a_pinned_subset_says_so():
    """A different variable cannot be selected from a subset, and the message describes that.

    Test scenario:
        A ``Variable`` is a ``NetCDF`` subclass reporting no names of its own, so the container wording
        used to answer "is not in this NetCDF, which carries []" — a true sentence about the wrong
        situation.
    """
    pinned = _single_variable_netcdf().get_variable("t2m")
    with pytest.raises(ValueError, match="already the variable 't2m'"):
        qp._pinned_variable(pinned, "other")


def test_variable_with_no_raster_plane_is_refused_by_name():
    """A variable pyramids cannot expose as a raster plane is refused by name (review L3).

    Test scenario:
        ``NetCDF.get_variable`` answers a ``LabeledArray`` for a 1-D or non-numeric variable. That is
        neither a Dataset nor a FeatureCollection, so the input gate used to complain about the *pinned*
        type — a type the caller never named. Exercised with a container whose ``get_variable`` answers
        one, since such a variable cannot be built through ``from_array`` here.
    """
    from pyramids.netcdf import NetCDF

    class _NoRasterPlane(NetCDF):
        def __init__(self):  # noqa: D107 - a stand-in for a container holding a 1-D variable
            pass

        variable_names = ["station_id"]

        @staticmethod
        def get_variable(name):
            return object()

    container = _NoRasterPlane()
    with pytest.raises(ValueError, match="has no raster plane to draw"):
        qp._pinned_variable(container, "station_id")


class TestSceneKw:
    """`scene_kw` — the scene's settings, kept in their own namespace."""

    @pytest.fixture
    def dem(self):
        """A single-band raster to draw.

        Returns:
            The bundled accumulation raster.
        """
        from pyramids.dataset import Dataset

        return Dataset.read_file("examples/data/acc4000.tif")

    def test_a_scene_setting_reaches_the_constructor(self, dem):
        """A `scene_kw` entry is applied when the scene is built.

        Test scenario:
            `figsize` is read only at construction and `quickmap` builds the scene, so without a way
            to pass it a one-call plot cannot choose a figure size at all.
        """
        plain = qp.quickmap(dem, band=1)
        tuned = qp.quickmap(dem, band=1, scene_kw={"figsize": (14.0, 9.0)})
        assert tuple(plain.fig.get_size_inches()) != tuple(
            tuned.fig.get_size_inches()
        ), "the setting must change the scene, not merely be accepted"
        assert tuple(tuned.fig.get_size_inches()) == (14.0, 9.0), (
            f"expected (14, 9), got {tuple(tuned.fig.get_size_inches())}"
        )

    def test_both_namespaces_are_honoured_in_one_call(self, dem, monkeypatch):
        """A scene setting and a render keyword are applied to their own objects in the same call.

        Test scenario:
            This is what two earlier attempts on this branch got wrong by inferring from signatures.
            `height` is the web map's pixel height, `WebMap.extrusion`'s extrusion height, and — out
            of a builder's `**opts`, declared nowhere — a Datashader canvas height, so no signature
            comparison can place it. Here the scene's `figsize` and the render's `cmap` travel
            together and both arrive, which is only possible because they never share a namespace.
        """
        drawn = []
        real = Map.field

        def spy(self, data, **kwargs):
            drawn.append(kwargs)
            return real(self, data, **kwargs)

        monkeypatch.setattr(Map, "field", spy)
        scene = qp.quickmap(
            dem, band=1, scene_kw={"figsize": (14.0, 9.0)}, cmap="magma"
        )
        assert tuple(scene.fig.get_size_inches()) == (14.0, 9.0), (
            f"the scene setting should reach the scene, got {tuple(scene.fig.get_size_inches())}"
        )
        assert drawn, "the builder should have been called"
        assert drawn[0].get("cmap") == "magma", (
            f"the render keyword should reach the builder, got {drawn}"
        )
        assert "figsize" not in drawn[0], (
            f"the scene setting must not also be offered to the builder: {drawn}"
        )

    def test_an_unknown_scene_setting_is_refused_by_the_constructor(self, dem):
        """A `scene_kw` key the scene does not take is named by the scene itself.

        Test scenario:
            `scene_kw` means "these are for the scene", so its contents get that class's own answer.
            Screening them here would mean maintaining a second opinion about every tier's
            constructor — the very coupling this design removes.
        """
        with pytest.raises(TypeError, match="not_a_scene_option"):
            qp.quickmap(dem, band=1, scene_kw={"not_a_scene_option": 1})

    def test_no_scene_kw_leaves_the_defaults_alone(self, dem):
        """Omitting `scene_kw` changes nothing about how the scene is built.

        Test scenario:
            The parameter is additive: every existing call must build exactly the scene it did
            before, which is what makes this safe to land.
        """
        assert tuple(qp.quickmap(dem, band=1).fig.get_size_inches()) == (8.0, 8.0), (
            "the default figure size must be unchanged"
        )

    def test_the_callers_mapping_is_not_mutated(self, dem):
        """`_scene_of` leaves the mapping it was given exactly as it found it.

        Args:
            dem: The raster fixture.

        Test scenario:
            The helper merges rather than updates, so a caller reusing one dict across several plots
            cannot have it filled in with another call's seeded values.
        """
        settings = {"figsize": (11.0, 7.0)}

        with qp.quickmap(dem, band=1, scene_kw=settings):
            pass

        assert settings == {"figsize": (11.0, 7.0)}, (
            f"the caller's mapping must be untouched, got {settings}"
        )

    def test_an_empty_mapping_behaves_as_none(self, dem):
        """An empty `scene_kw` is the same as omitting it.

        Args:
            dem: The raster fixture.

        Test scenario:
            `None` and `{}` are distinct inputs that must not diverge: a caller building the mapping
            programmatically can legitimately end up with an empty one, and that should not be a
            different plot from passing nothing.
        """
        with qp.quickmap(dem, band=1, scene_kw={}) as empty:
            empty_size = tuple(empty.fig.get_size_inches())
        with qp.quickmap(dem, band=1) as omitted:
            omitted_size = tuple(omitted.fig.get_size_inches())

        assert empty_size == omitted_size, (
            f"an empty scene_kw must match omitting it, got {empty_size} vs {omitted_size}"
        )

    def test_any_mapping_is_accepted_not_only_a_dict(self, dem):
        """A read-only `Mapping` works, as the annotation promises.

        Args:
            dem: The raster fixture.

        Test scenario:
            The parameter is annotated `Mapping`, not `dict`, so a `MappingProxyType` — what a caller
            gets from a frozen settings object — has to be accepted. A `dict`-only implementation
            (one that called `.update` or `.pop`) would raise here.
        """
        settings = types.MappingProxyType({"figsize": (12.0, 5.0)})

        with qp.quickmap(dem, band=1, scene_kw=settings) as scene:
            size = tuple(scene.fig.get_size_inches())

        assert size == (12.0, 5.0), f"a read-only Mapping must be accepted, got {size}"

    def test_a_caller_setting_overrides_the_backend_default(self):
        """A `scene_kw` entry wins over a default this layer would otherwise seed.

        Test scenario:
            `quickmap` seeds the matplotlib tier's `crs` with 3857. A caller who names one in
            `scene_kw` should get theirs, rather than the seed silently winning.
        """

        class Scene:
            """A stand-in scene recording its CRS."""

            def __init__(self, *, crs=None):
                """Record the CRS it was built with."""
                self.crs = crs

        assert qp._scene_of(Scene, {"crs": 4326}, crs=3857).crs == 4326, (
            "the caller's value must win over the seeded one"
        )


class TestBackendAliases:
    """``static`` is accepted as a spelling of the matplotlib backend."""

    @pytest.fixture
    def dem(self):
        """A single-band raster to draw.

        Returns:
            The bundled accumulation raster.
        """
        from pyramids.dataset import Dataset

        return Dataset.read_file("examples/data/acc4000.tif")

    @pytest.mark.parametrize("spelling", ["static", "matplotlib"])
    def test_both_spellings_build_the_same_tier(self, dem, spelling):
        """``static`` and its alias ``matplotlib`` both build this package's `Map`.

        Args:
            dem: The raster fixture.
            spelling: The backend name to ask for.

        Test scenario:
            ``static`` is the canonical name — the one `BACKEND_CAPABILITIES` is keyed on and the one
            pyramids' registry serves this tier under, because `Dataset.plot` reserves
            ``"matplotlib"`` for its own cleopatra path. ``matplotlib`` stays accepted here so the
            name this package used for four releases keeps working.
        """
        with qp.quickmap(dem, band=1, backend=spelling) as built:
            assert isinstance(built, Map), f"expected a Map, got {type(built)}"

    @pytest.mark.parametrize("alias", sorted(qp.BACKEND_ALIASES))
    def test_every_alias_resolves_to_a_real_backend(self, alias):
        """Each alias names a canonical backend, and is not a backend itself.

        Args:
            alias: One key of `BACKEND_ALIASES`.

        Test scenario:
            Parametrised over the table rather than listed by hand, so a thirteenth alias is one row
            and cannot be added without being checked. Both halves matter: the target has to be a
            real capability row, or the alias resolves to something `quickmap` then refuses as
            unknown; and the alias must *not* be a row of its own, or the tier is counted twice in
            the support matrix and in every table built from `BACKEND_CAPABILITIES`.
        """
        target = qp.BACKEND_ALIASES[alias]

        assert qp._canonical_backend(alias) == target, (
            f"{alias!r} should canonicalise to {target!r}, got {qp._canonical_backend(alias)!r}"
        )
        assert target in qp.BACKEND_CAPABILITIES, (
            f"{alias!r} points at {target!r}, which is not a backend: "
            f"{sorted(qp.BACKEND_CAPABILITIES)}"
        )
        assert alias not in qp.BACKEND_CAPABILITIES, (
            f"{alias!r} must be an alias, not a capability row of its own"
        )

    @pytest.mark.parametrize("alias", sorted(qp.BACKEND_ALIASES))
    def test_every_alias_is_accepted_by_quickmap(self, alias, dem, mocker):
        """Asking for a tier by its engine name builds that tier's scene.

        Args:
            alias: One key of `BACKEND_ALIASES`.
            dem: The raster fixture.
            mocker: pytest-mock fixture, used to stub the builder so no engine is needed.

        Test scenario:
            Resolving in `_canonical_backend` is not the same as being usable: the name has to pass
            `quickmap`'s own validation and reach the tier helper. The builders are stubbed because
            three of the four tiers need an extra this environment does not have — what is asserted
            is that the call is *dispatched*, not what it draws.
        """
        target = qp.BACKEND_ALIASES[alias]
        if target != "static":
            pytest.importorskip(
                {"interactive": "holoviews", "web": "maplibre", "3d": "pyvista"}[target]
            )

        with qp.quickmap(dem, band=1, backend=alias) as built:
            assert built is not None, f"backend={alias!r} should have built a scene"

    def test_the_alias_resolves_before_the_capability_table_is_read(self):
        """The alias is canonicalised, so the capability table needs no row of its own.

        Test scenario:
            `BACKEND_CAPABILITIES` is keyed on the canonical names and drives the support matrix. An
            alias that reached it unresolved would be refused as unknown; one that gained a row there
            would double-count the tier in every table built from it.
        """
        assert qp._canonical_backend("matplotlib") == "static", (
            "'matplotlib' should canonicalise to 'static', got "
            f"{qp._canonical_backend('matplotlib')!r}"
        )
        assert "matplotlib" not in qp.BACKEND_CAPABILITIES, (
            "the alias must not be a capability row of its own"
        )
        assert "static" in qp.BACKEND_CAPABILITIES, (
            f"the canonical name must be the keyed one, got {sorted(qp.BACKEND_CAPABILITIES)}"
        )

    @pytest.mark.parametrize("name", ["static", "interactive", "3d", "web", "nope"])
    def test_every_other_name_is_passed_through_untouched(self, name):
        """Only a known alias is rewritten; every other name reaches the refusal as written.

        Args:
            name: A canonical backend name, or one that is not a backend at all.

        Test scenario:
            A canonicaliser that altered anything else would either hide a typo behind a working
            backend or report the wrong name in the refusal.
        """
        assert qp._canonical_backend(name) == name, (
            f"{name!r} should be unchanged, got {qp._canonical_backend(name)!r}"
        )

    def test_an_unknown_backend_is_still_refused_and_names_the_alias(self, dem):
        """An unknown name is refused, and the refusal lists ``static`` as an accepted spelling.

        Test scenario:
            The refusal is where a caller learns the vocabulary, so it has to mention the alias now
            that one exists — it used to gloss ``'matplotlib' (static)``, which read as a
            description of the tier rather than a name that would work.
        """
        with pytest.raises(ValueError, match="unknown backend") as caught:
            qp.quickmap(dem, band=1, backend="nope")

        assert "'static'" in str(caught.value), (
            f"the refusal should offer 'static' as a spelling, got {caught.value}"
        )

    def test_a_non_string_backend_is_handed_through_untouched(self):
        """The canonicaliser does not raise on a value it cannot look up.

        Test scenario:
            It is a mapping lookup, and `BACKEND_ALIASES.get(["static"])` would raise
            `TypeError: unhashable type: 'list'` from the alias table itself — a new failure, in a
            new place, for an input that already had an answer. The `isinstance` guard hands a
            non-string straight on, so the call fails where it always did.
        """
        assert qp._canonical_backend(["static"]) == ["static"], (
            "a non-string backend must be handed through untouched"
        )

    def test_an_alias_does_not_bypass_a_builders_capability_gate(self, monkeypatch):
        """A verb's `kind` refusal is reached through an alias, not skipped by it.

        Args:
            monkeypatch: pytest fixture, used to register a throwaway alias.

        Test scenario:
            The per-verb wrappers (`field`, `contours`, …) read `backend=` themselves and look it up
            in `BACKEND_CAPABILITIES` to decide whether that tier has the renderer the verb names.
            The table is keyed on canonical names, so an alias found nothing, `supported` came back
            `None`, and the whole `CapabilityError` gate was skipped — the call then worked anyway
            because `quickmap` canonicalises downstream. Harmless for `static`, whose tier does have
            `kind`; not harmless as an invariant. Asserted with an alias aimed at the web tier, which
            declares no `raster_renderer`, so the refusal is the behaviour under test rather than an
            incidental one.
        """
        monkeypatch.setattr(
            qp,
            "BACKEND_ALIASES",
            types.MappingProxyType({**qp.BACKEND_ALIASES, "web-alias": "web"}),
        )

        with pytest.raises(qp.CapabilityError, match="does not have"):
            qp.contours("unused-data", backend="web-alias")

    @pytest.mark.xfail(
        strict=True,
        reason="an unhashable backend leaks TypeError from the capability-table membership test "
        "instead of the curated ValueError every other bad backend gets; pre-existing, and an "
        "isinstance check in front of that test would close it",
    )
    def test_a_non_string_backend_is_refused_like_any_other(self, dem):
        """Every unusable `backend=` should get the same curated refusal.

        Test scenario:
            States the contract rather than the current behaviour, which is the leaked
            `TypeError: unhashable type: 'list'`. Pinning that `TypeError` instead — as the first
            version of this test did — would make the obvious improvement read as a regression, so
            it is an `xfail(strict=True)`: it flips to XPASS the moment the refusal is made uniform,
            which is the signal to delete the marker.
        """
        with pytest.raises(ValueError, match="unknown backend"):
            qp.quickmap(dem, band=1, backend=["static"])


class TestDocCommentOwnership:
    """Each module-level `#:` block documents the symbol it sits on."""

    @staticmethod
    def _preceding_doc_comment(source: str, symbol: str) -> str:
        """The `#:` run immediately above a module-level assignment.

        Args:
            source: The module's source text.
            symbol: The assigned name to look above.

        Returns:
            str: the joined `#:` lines directly preceding that assignment, or `""` if it has none.
        """
        lines = source.splitlines()
        index = next(
            (
                i
                for i, line in enumerate(lines)
                if line.startswith(f"{symbol}:") or line.startswith(f"{symbol} =")
            ),
            None,
        )
        assert index is not None, (
            f"{symbol} is not assigned at module level in this source"
        )
        collected = []
        cursor = index - 1
        while cursor >= 0 and lines[cursor].startswith("#:"):
            collected.append(lines[cursor][2:].strip())
            cursor -= 1
        return " ".join(reversed(collected))

    def test_the_capability_table_keeps_its_own_documentation(self):
        """`BACKEND_CAPABILITIES`' prose stays on `BACKEND_CAPABILITIES`.

        Test scenario:
            A `#:` run attaches to the assignment that follows it, so a new constant inserted between
            that prose and its assignment silently re-homes the whole block. It happened here: the
            ~20-line explanation of each tier's row ended up documenting `BACKEND_ALIASES`, and the
            module's most-referenced datum — cited by a dozen docstrings and four tests — was left
            with no doc-comment at all. Nothing at runtime can see this, which is why it is asserted
            against the source.
        """
        source = pathlib.Path(qp.__file__).read_text(encoding="utf-8")

        prose = self._preceding_doc_comment(source, "BACKEND_CAPABILITIES")

        assert prose, "BACKEND_CAPABILITIES must keep a doc-comment of its own"
        assert "capab" in prose.lower() or "tier" in prose.lower(), (
            f"the block above BACKEND_CAPABILITIES should describe the capability table, got "
            f"{prose[:120]!r}"
        )

    def test_the_alias_table_has_its_own_documentation(self):
        """`BACKEND_ALIASES`' prose is about aliases, not about capability rows.

        Test scenario:
            The other half of the same mistake: whatever sits above `BACKEND_ALIASES` must be its
            own, so a reader of the rendered docs is told what the alias table is rather than how
            each tier declares its capabilities.
        """
        source = pathlib.Path(qp.__file__).read_text(encoding="utf-8")

        prose = self._preceding_doc_comment(source, "BACKEND_ALIASES")

        assert "spelling" in prose.lower() or "alias" in prose.lower(), (
            f"the block above BACKEND_ALIASES should describe the alias table, got {prose[:120]!r}"
        )
        assert "stays with U-3" not in prose, (
            "the capability table's prose has been re-homed onto BACKEND_ALIASES"
        )
