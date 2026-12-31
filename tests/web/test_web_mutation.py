"""Live layer mutation on the web tier — ``restyle`` and ``filter`` (WBT-1).

The tier is spec-driven and rebuild-based, so both builders record on the layer's ``LayerSpec`` and redraw
through ``_change`` (exactly as ``set_visible`` does); the assertions here read the recorded description back,
which is what a saved page and a re-render are built from.

Lives under ``tests/web/``, which the ``test-web`` pixi task runs in the ``web`` env.
"""

import pathlib

import geopandas as gpd
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from shapely.geometry import LineString, Point

from digitalearth.base import registry
from digitalearth.base.crs import OffLimbError
from digitalearth.base.sources import get_source
from digitalearth.base.symbology import MISSING_COLOR
from digitalearth.web import DetailField, WebMap
from digitalearth.web.builders import raster


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


@pytest.fixture
def points():
    """Two points carrying a class column, in EPSG:4326.

    Returns:
        The GeoDataFrame.
    """
    return gpd.GeoDataFrame(
        {"klass": ["a", "b"]},
        geometry=[Point(4.9, 52.4), Point(5.0, 52.5)],
        crs=4326,
    )


@pytest.fixture
def moved():
    """Return one point elsewhere, with a class of its own."""
    return gpd.GeoDataFrame({"klass": ["c"]}, geometry=[Point(6.0, 53.0)], crs=4326)


def _as_given(form, table, path):
    """Return a table as the caller hands it over: itself, or the path it was written to."""
    if form == "memory":
        return table
    table.to_file(path, driver="GeoJSON")
    return str(path)


def _calls(web_map, name):
    """Return the arguments of every recorded call of one name."""
    return [
        args for method, args in web_map.render().to_dict()["calls"] if method == name
    ]


def _source(web_map):
    """Return the first source the page is given."""
    return _calls(web_map, "addSource")[0][1]


def _drawn(web_map):
    """Return the coordinates of the features the page is given."""
    features = _source(web_map)["data"]["features"]
    return [feature["geometry"]["coordinates"] for feature in features]


def _raster(corner, *, corner_at=0.0, epsg=4326):
    """Return a two by two raster whose last cell is `corner`."""
    from pyramids.dataset import Dataset, GeoReference

    return Dataset.from_array(
        arr=np.array([[0, 1], [2, corner]], dtype="float32"),
        geo_ref=GeoReference(
            geo=(corner_at, 1.0, 0.0, corner_at + 2.0, 0.0, -1.0), epsg=epsg
        ),
        no_data_value=-9999.0,
    )


#: A layer of each way a column is read: by an encoding, inside a MapLibre expression, and off a deck.gl row.
READS_V = {
    "colour": lambda m, table: m.points(table, column="v"),
    "size": lambda m, table: m.points(table, size_column="v"),
    "text": lambda m, table: m.labels(table, "v"),
    "weight": lambda m, table: m.heatmap(table, weight="v"),
    "extrusion": lambda m, table: m.extrusion(table, height="v"),
    "deck height": lambda m, table: m.columns(table, "v"),
    "deck weight": lambda m, table: m.hexbin(table, weight="v"),
    "cluster total": lambda m, table: m.cluster(table, color_by="v"),
    "elevation": lambda m, table: m.point_cloud(table, z_column="v"),
    "filter": lambda m, table: m.points(table, name="p").filter(
        "p", [">", ["get", "v"], 0]
    ),
    "cell ids": lambda m, table: m.cells(
        table.assign(v=["8928308280fffff", "89283082803ffff"]), "v"
    ),
    "timestamps": lambda m, table: m.trips(
        table.assign(v=[[0, 1]] * 2).set_geometry([LineString([(4, 52), (5, 53)])] * 2),
        timestamps="v",
    ),
}


def _codes(*codes):
    """Return a two by two raster of land-cover codes."""
    from pyramids.dataset import Dataset, GeoReference

    return Dataset.from_array(
        arr=np.array(codes, dtype="int16").reshape(2, 2),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999,
    )


class TestRestyle:
    """`restyle` merges MapLibre paint onto a layer's recorded style."""

    def test_it_sets_the_named_paint_property(self, points):
        """An underscore keyword lands as the hyphenated MapLibre paint key.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs").restyle("obs", circle_opacity=0.25)
        assert drawn.get_layer("obs").symbology.props["paint"]["circle-opacity"] == 0.25

    def test_it_keeps_the_other_paint_untouched(self, points):
        """Re-styling one property leaves the radius the builder set in place.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        radius_before = drawn.get_layer("obs").symbology.props["paint"]["circle-radius"]
        drawn.restyle("obs", circle_opacity=0.4)
        paint_after = drawn.get_layer("obs").symbology.props["paint"]
        assert paint_after["circle-radius"] == radius_before
        assert paint_after["circle-opacity"] == 0.4

    def test_it_refuses_an_unknown_layer(self, points):
        """A paint change to a layer that is not there names the ids that are.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        with pytest.raises(KeyError):
            drawn.restyle("nope", circle_opacity=0.5)


class TestFilter:
    """`filter` records a MapLibre expression on a layer, stored as nested tuples."""

    def test_it_records_the_expression_as_nested_tuples(self, points):
        """A list expression is frozen to nested tuples on the layer.

        Args:
            points: The two-point fixture.
        """
        drawn = (
            WebMap()
            .points(points, name="obs")
            .filter("obs", ["==", ["get", "klass"], "a"])
        )
        assert drawn.get_layer("obs").filter == ("==", ("get", "klass"), "a")

    def test_it_reaches_the_drawn_maplibre_layer(self, points):
        """The expression is applied to the drawn layer (as a JSON list), not only recorded on the spec.

        Args:
            points: The two-point fixture.
        """
        drawn = (
            WebMap()
            .points(points, name="obs")
            .filter("obs", ["==", ["get", "klass"], "a"])
        )
        built = drawn._renderer.drawn["obs"].layer
        assert built.filter == ["==", ["get", "klass"], "a"]

    def test_clearing_removes_the_filter_from_the_drawn_layer(self, points):
        """Clearing the filter leaves the drawn layer with no filter.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        drawn.filter("obs", ["==", ["get", "klass"], "a"])
        drawn.filter("obs", None)
        assert drawn._renderer.drawn["obs"].layer.filter is None

    def test_none_clears_the_filter(self, points):
        """Passing ``None`` leaves the layer with no filter.

        Args:
            points: The two-point fixture.
        """
        drawn = (
            WebMap()
            .points(points, name="obs")
            .filter("obs", ["==", ["get", "klass"], "a"])
        )
        drawn.filter("obs", None)
        assert drawn.get_layer("obs").filter is None

    def test_it_refuses_an_unknown_layer(self, points):
        """A filter on a layer that is not there is refused.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        with pytest.raises(KeyError):
            drawn.filter("nope", ["==", ["get", "klass"], "a"])

    def test_a_string_filter_is_refused_at_the_call(self, points):
        """A SQL-like string filter is rejected at the call, not deferred to an opaque render error.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        with pytest.raises(ValueError, match="MapLibre JSON expression"):
            drawn.filter("obs", "klass = 'a'")


class TestSetData:
    """`set_data` repoints a layer at new data, keeping its id, kind and style."""

    def test_it_repoints_a_path_source_at_the_new_file(self, tmp_path, points):
        """After the swap the recorded source references the second file, not the first.

        Args:
            tmp_path: pytest's per-test directory.
            points: The two-point fixture (written out as the first file).
        """
        other = gpd.GeoDataFrame(geometry=[Point(6.0, 53.0)], crs=4326)
        first = tmp_path / "first.geojson"
        second = tmp_path / "second.geojson"
        points.to_file(first, driver="GeoJSON")
        other.to_file(second, driver="GeoJSON")
        drawn = WebMap().points(str(first), name="obs").set_data("obs", str(second))
        assert "second.geojson" in drawn.figure_spec.sources["obs"].uri

    @pytest.mark.parametrize("before", ["path", "memory"])
    @pytest.mark.parametrize("after", ["path", "memory"])
    def test_the_page_draws_the_new_data(self, tmp_path, points, moved, before, after):
        """The figure named the new data while the page kept drawing the old."""
        old, new = (
            _as_given(form, table, tmp_path / f"{name}.geojson")
            for form, table, name in ((before, points, "a"), (after, moved, "b"))
        )
        web_map = WebMap().points(old, name="obs").set_data("obs", new)
        assert _drawn(web_map) == [[6.0, 53.0]]

    def test_data_may_be_swapped_again_and_back(self, points, moved):
        """Each in-memory table is told apart from the one before it."""
        web_map = WebMap().points(points, name="obs").set_data("obs", moved)
        assert _drawn(web_map.set_data("obs", points)) == [[4.9, 52.4], [5.0, 52.5]]
        assert _drawn(web_map.set_data("obs", moved)) == [[6.0, 53.0]]

    def test_a_raster_layer_draws_the_new_raster(self):
        """The picture is drawn from the values, so it changes with them."""
        web_map = WebMap().field(_raster(3), name="r")
        before = _source(web_map)["url"]
        assert _source(web_map.set_data("r", _raster(0)))["url"] != before

    def test_a_deck_layer_draws_the_new_data(self, points, moved):
        """deck.gl takes its rows with the overlay, which is built from the same drawing."""
        web_map = WebMap().deck_scatter(points, name="gpu").set_data("gpu", moved)
        rows = web_map.to_deck_spec()["layers"][0]["data"]["features"]
        assert [row["geometry"]["coordinates"] for row in rows] == [[6.0, 53.0]]

    def test_a_popup_shows_the_new_values(self, points, moved):
        """The formatted text is worked out from the data the layer now draws."""
        web_map = WebMap().points(points, name="obs")
        web_map.popup(DetailField("klass", prefix="class ")).set_data("obs", moved)
        (feature,) = _source(web_map)["data"]["features"]
        assert feature["properties"]["de:click:0"] == "class c"

    @pytest.mark.parametrize(
        ("refused", "error"),
        [("missing.geojson", FileNotFoundError), ("raster", TypeError)],
    )
    def test_refused_data_leaves_the_layer_as_it_was(
        self, tmp_path, points, refused, error
    ):
        """Drawn, and named in the figure, whether the data is unreadable or of the wrong kind."""
        web_map = WebMap().points(points, name="obs")
        held = web_map.figure_spec.sources["obs"]
        data = _raster(3) if refused == "raster" else str(tmp_path / refused)
        with pytest.raises(error):
            web_map.set_data("obs", data)
        assert _drawn(web_map) == [[4.9, 52.4], [5.0, 52.5]]
        assert web_map.figure_spec.sources["obs"] == held

    def test_a_figure_taken_before_the_swap_still_draws_the_old_data(
        self, points, moved
    ):
        """It is a value: what the map does next is not its business."""
        web_map = WebMap().points(points, name="obs")
        taken = web_map.figure_spec
        web_map.set_data("obs", moved)
        assert _drawn(WebMap.from_figure(taken)) == [[4.9, 52.4], [5.0, 52.5]]

    def test_a_file_written_again_is_read_again(self, tmp_path, points, moved):
        """A model run that writes its result over the last one is given by the same path."""
        path = _as_given("path", points, tmp_path / "result.geojson")
        web_map = WebMap().points(path, name="obs")
        _as_given("path", moved, path)
        assert _drawn(web_map.set_data("obs", path)) == [[6.0, 53.0]]

    @pytest.mark.parametrize("form", ["path", "memory"])
    @pytest.mark.parametrize("build", sorted(READS_V))
    def test_data_without_a_column_the_layer_reads_is_refused(
        self, tmp_path, points, build, form
    ):
        """The builder refuses such a table; drawn from it, the layer lost its colours, sizes or text."""
        table = points.assign(v=[1.0, 2.0])
        if build == "extrusion":
            table = table.set_geometry(table.to_crs(3857).buffer(1e3).to_crs(4326))
        web_map = READS_V[build](WebMap(), table)
        (layer_id,) = web_map.layer_ids
        held = web_map.figure_spec.sources[layer_id]
        poorer = _as_given(form, table.drop(columns="v"), tmp_path / "b.geojson")
        with pytest.raises(KeyError, match=f"{layer_id!r}.*'v'"):
            web_map.set_data(layer_id, poorer)
        assert web_map.figure_spec.sources[layer_id] == held

    def test_a_name_the_first_data_did_not_have_is_not_asked_for(self, points, moved):
        """A caller's own expression may look for a property that is only sometimes there."""
        web_map = WebMap().points(points, name="obs")
        web_map.restyle("obs", circle_opacity=["coalesce", ["get", "faded"], 1])
        assert _drawn(web_map.set_data("obs", moved)) == [[6.0, 53.0]]

    def test_data_that_cannot_be_placed_leaves_the_layer_as_it_was(self):
        """It is warned about and skipped, as a builder skips it, and the map still draws what it names."""
        web_map = WebMap().field(_raster(3), name="r")
        before, held = _source(web_map)["url"], web_map.figure_spec.sources["r"]
        registered = set(registry._OBJECTS)
        web_map.set_data("r", _raster(99, corner_at=1e9, epsg=3857))
        assert _source(web_map)["url"] == before
        assert web_map.figure_spec.sources["r"] == held
        assert set(registry._OBJECTS) == registered

    def test_a_strict_map_raises_for_data_that_cannot_be_placed(self):
        """The layer is kept there too."""
        web_map = WebMap(strict=True).field(_raster(3), name="r")
        before, held = _source(web_map)["url"], web_map.figure_spec.sources["r"]
        far = _raster(99, corner_at=1e9, epsg=3857)
        with pytest.raises(OffLimbError):
            web_map.set_data("r", far)
        assert _source(web_map)["url"] == before
        assert web_map.figure_spec.sources["r"] == held

    def test_a_hidden_layer_takes_the_data_and_stays_hidden(self, points, moved):
        """Hidden is not the same as skipped, which would put the old data back."""
        web_map = WebMap().points(points, name="obs").set_visible("obs", False)
        assert _drawn(web_map.set_data("obs", moved)) == [[6.0, 53.0]]
        ((layer, _),) = _calls(web_map, "addLayer")
        assert layer["layout"]["visibility"] == "none"

    @pytest.mark.parametrize("change", ["rewritten", "gone"])
    def test_the_first_file_is_not_needed_to_keep_the_layer(self, tmp_path, change):
        """What was drawn is put back, and not read again from a file that may have changed since."""
        path = str(tmp_path / "result.tif")
        _raster(3).io.to_file(path)
        web_map = WebMap().field(path, name="r")
        before = _source(web_map)["url"]
        pathlib.Path(path).unlink()
        far = _raster(99, corner_at=1e9, epsg=3857)
        if change == "rewritten":
            far.io.to_file(path)
            far = path
        assert web_map.set_data("r", far) is web_map
        assert _source(web_map)["url"] == before
        assert [layer["id"] for layer, *_ in _calls(web_map, "addLayer")] == ["r"]

    def test_a_raster_is_coloured_on_the_scale_its_key_shows(self):
        """Ten times the values were drawn in the same colours, under a key that ended at the old ones."""
        web_map = WebMap().field(_raster(3), name="r").colorbar()
        key = _calls(web_map, "addControl")
        web_map.set_data("r", _raster(300))
        assert _calls(web_map, "addControl") == key
        fixed = WebMap().field(_raster(300), name="r", vmin=0, vmax=3)
        assert _source(web_map)["url"] == _source(fixed)["url"]

    def test_a_cluster_recovers_from_an_empty_result(self, points):
        """Its total is made in the browser, so no table has a column of that name."""
        table = points.assign(v=[1.0, 2.0])
        web_map = WebMap().cluster(table, color_by="v")
        (layer_id,) = web_map.layer_ids
        web_map.set_data(layer_id, table.iloc[:0]).set_data(layer_id, table)
        assert len(_drawn(web_map)) == 2

    def test_a_code_the_key_does_not_list_is_drawn_as_missing(self, monkeypatch):
        """A new land-cover class took the colour of the nearest known one, and the key confirmed it."""
        drawn = []
        encode = raster._png_bytes
        monkeypatch.setattr(
            raster, "_png_bytes", lambda c: drawn.append(c) or encode(c)
        )
        web_map = WebMap().field(_codes(1, 1, 2, 3), name="r", scheme="categorical")
        web_map.set_data("r", _codes(1, 2, 3, 7))
        first, second = drawn[0].reshape(-1, 4), drawn[-1].reshape(-1, 4)
        assert (second[:3] == first[[0, 2, 3]]).all()
        assert tuple(second[3]) == to_rgba(MISSING_COLOR)

    @pytest.mark.parametrize("build", ["field", "rgb_composite"])
    @pytest.mark.parametrize("given", [lambda dataset: dataset, get_source])
    def test_a_raster_too_large_for_the_page_is_refused(
        self, monkeypatch, given, build
    ):
        """As the builder refuses it, before its pixels are written into the page."""
        if build == "field":
            web_map = WebMap().field(_raster(3), name="r")
            larger = given(_raster(9))
        else:
            web_map = WebMap().rgb_composite(_raster(3), bands=(1, 1, 1), name="r")
            larger = _raster(9)
        monkeypatch.setattr(raster, "_LARGE_RASTER_PIXELS", 3)
        with pytest.raises(ValueError, match=r"set_data\(\).*too large to inline"):
            web_map.set_data("r", larger)

    def test_a_raster_is_measured_as_it_is_drawn(self, monkeypatch):
        """After it is reprojected, so what the builder takes is taken here."""
        there = _raster(3, corner_at=5e5, epsg=32631)
        cells = WebMap()._to_display_raster(there)
        monkeypatch.setattr(raster, "_LARGE_RASTER_PIXELS", cells.rows * cells.columns)
        web_map = WebMap().field(there, name="r")
        assert web_map.set_data("r", there) is web_map
        monkeypatch.setattr(
            raster, "_LARGE_RASTER_PIXELS", cells.rows * cells.columns - 1
        )
        with pytest.raises(ValueError, match="too large to inline"):
            web_map.set_data("r", there)

    @pytest.mark.parametrize(
        ("build", "values"),
        [("size", ["1", "2"]), ("size", [True, False])]
        + [
            (build, ["x", "y"])
            for build in ("size", "colour", "weight", "cluster total")
        ],
    )
    def test_values_that_are_no_numbers_are_refused(self, points, build, values):
        """By the rule of the builder: the browser would draw every one of them alike."""
        web_map = READS_V[build](WebMap(), points.assign(v=[1.0, 2.0]))
        (layer_id,) = web_map.layer_ids
        table = points.assign(v=values)
        with pytest.raises(ValueError, match="'v'"):
            web_map.set_data(layer_id, table)

    @pytest.mark.parametrize("build", ["size", "colour", "weight"])
    def test_an_empty_table_is_drawn_empty(self, points, build):
        """No result is a result: there are no values to be anything else."""
        table = points.assign(v=[1.0, 2.0])
        web_map = READS_V[build](WebMap(), table)
        (layer_id,) = web_map.layer_ids
        assert _drawn(web_map.set_data(layer_id, table.iloc[:0])) == []

    def test_an_object_without_columns_is_registered_once(self, points):
        """Under the map's own name, which closing the map lets go."""
        web_map = WebMap().field(_raster(3), name="r")
        registered = set(registry._OBJECTS)
        web_map.set_data("r", get_source(_raster(9)))
        web_map.close()
        assert set(registry._OBJECTS) <= registered

    @pytest.mark.parametrize(
        "build",
        ["heatmap", "cluster", "hexbin", "gridbin", "density_contours", "columns"],
    )
    def test_a_layer_of_points_refuses_other_shapes(self, points, build):
        """As its builder does: it would draw nothing, or fail on a shape without an x."""
        table = points.assign(v=[1.0, 2.0])
        height = ("v",) if build == "columns" else ()
        web_map = getattr(WebMap(), build)(table, *height)
        (layer_id,) = web_map.layer_ids
        areas = table.set_geometry(table.to_crs(3857).buffer(1e3).to_crs(4326))
        with pytest.raises(TypeError, match=r"set_data\(\) needs point geometries"):
            web_map.set_data(layer_id, areas)

    @pytest.mark.parametrize("form", ["path", "memory"])
    @pytest.mark.parametrize("build", ["field", "rgb_composite"])
    def test_a_table_for_a_raster_layer_is_refused(self, tmp_path, points, build, form):
        """By what the layer draws, and not by a band the table happens to lack."""
        web_map = WebMap()
        if build == "field":
            web_map.field(_raster(3), name="r")
        else:
            web_map.rgb_composite(_raster(3), bands=(1, 1, 1), name="r")
        table = _as_given(form, points, tmp_path / "a.geojson")
        with pytest.raises(TypeError, match="'r' draws a raster; got "):
            web_map.set_data("r", table)

    def test_refused_data_leaves_nothing_behind(self, points, moved):
        """Neither a view that takes it in, nor the table itself, which no figure can name."""
        web_map = WebMap().columns(points.assign(v=[1.0, 2.0]), "v", name="obs")
        view = _calls(web_map, "fitBounds")
        registered = set(registry._OBJECTS)
        texts = moved.assign(v=["tall"])
        with pytest.raises(ValueError):
            web_map.set_data("obs", texts)
        assert _calls(web_map, "fitBounds") == view
        assert set(registry._OBJECTS) == registered

    def test_the_colours_stay_those_of_the_first_data(self, points, moved):
        """Two results can then be read off one key."""
        web_map = WebMap().points(points.assign(v=[1.0, 2.0]), name="obs", column="v")
        before = _calls(web_map, "addLayer")
        web_map.set_data("obs", moved.assign(v=[90.0]))
        assert _calls(web_map, "addLayer") == before

    @pytest.mark.parametrize("chosen", [None, [4.0, 52.0, 5.0, 53.0]])
    def test_the_view_takes_in_both_unless_it_is_fixed(self, points, moved, chosen):
        """The new data is on screen without losing sight of the old."""
        web_map = WebMap().points(points, name="obs")
        if chosen:
            web_map.set_bounds(chosen)
        ((bounds, *_),) = _calls(web_map.set_data("obs", moved), "fitBounds")
        assert list(bounds) == (chosen or [4.9, 52.4, 6.0, 53.0])

    def test_closing_the_map_lets_every_table_go(self, points, moved):
        """Not only the one it drew last."""
        web_map = WebMap().points(points, name="obs").set_data("obs", moved)
        taken = web_map.figure_spec.sources["obs"]
        web_map.close()
        with pytest.raises(KeyError):
            taken.open()

    def test_it_refuses_a_layer_with_no_source(self):
        """A graticule draws from no data, so there is nothing for set_data to replace."""
        drawn = WebMap().graticule(name="grid")
        source_id = drawn.get_layer("grid").source_id
        assert source_id is None
        with pytest.raises(ValueError, match="no data source"):
            drawn.set_data("grid", "whatever.geojson")

    def test_it_refuses_an_unknown_layer(self, points):
        """Replacing the data of a layer that is not there is refused.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        with pytest.raises(KeyError):
            drawn.set_data("nope", points)
