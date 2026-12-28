"""A large table goes to the page as numbers instead of text (#426).

The page's script is run with `node` on what a map records; `test_web_export_smoke.py` reads the colours a browser
draws from it.
"""

import json
import shutil
import subprocess
from base64 import b64decode

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box, shape

from digitalearth.web import WebMap
from digitalearth.web.builders import columns
from digitalearth.web.client.page import PageWriter
from digitalearth.web.output import htmldoc

#: What each layer of a page becomes: the class it asks for, and the data that is handed to it.
READ = """
globalThis.window = globalThis;
class Layer {
  constructor(props) { this.props = props; this.id = props.id; }
  clone(props) { return new this.constructor({ ...this.props, ...props }); }
}
class GeoJsonLayer extends Layer {}
class PolygonLayer extends Layer {}
class PointCloudLayer extends Layer {}
globalThis.deck = { GeoJsonLayer, PolygonLayer, PointCloudLayer };
"""


def _run(script):
    """Run `script` after the page's scripts and return what it prints."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    assets = [htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS]
    result = subprocess.run(
        [node, "-"],
        input="\n".join([READ, *assets, script]),
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _layer(web_map):
    """Return the one deck.gl layer a map draws."""
    (layer,) = web_map.layers
    return layer


@pytest.fixture
def small_limit(monkeypatch):
    """Send tables of three features and more as numbers, so a test needs no large one."""
    monkeypatch.setattr(columns, "PACKED_FROM", 3)


@pytest.fixture
def wells():
    """Return four points with a name, in degrees that 32-bit numbers cannot hold."""
    places = [Point(5.123456789 + i, 52.987654321 - i) for i in range(4)]
    return gpd.GeoDataFrame({"well": ["a", "b", None, "d"]}, geometry=places, crs=4326)


@pytest.fixture
def areas():
    """Return a square with a hole, a pair of squares and a triangle."""
    holed = Polygon(box(0, 0, 4, 4).exterior.coords, [box(1, 1, 2, 2).exterior.coords])
    pair = MultiPolygon([box(10, 0, 11, 1), box(12, 0, 13, 1)])
    triangle = Polygon([(20, 0), (21, 0), (21, 1)])
    return gpd.GeoDataFrame(
        {"size": [1, 2, 3]}, geometry=[holed, pair, triangle], crs=4326
    )


class TestWhatIsSent:
    """Which tables go as numbers, and what is in them."""

    def test_a_small_table_stays_geojson(self, wells):
        """A page of a few features can still be read by a person."""
        assert _layer(WebMap().deck_scatter(wells))["data"]["type"] == (
            "FeatureCollection"
        )

    def test_the_limit_is_a_few_thousand(self):
        """The smallest table that goes as numbers has `PACKED_FROM` features."""
        count = columns.PACKED_FROM
        places = shapely.points(np.linspace(0, 1, count), np.zeros(count))
        table = gpd.GeoDataFrame(geometry=places, crs=4326)
        assert "columns" in _layer(WebMap().deck_scatter(table))["data"]
        assert "columns" not in _layer(WebMap().deck_scatter(table[1:]))["data"]

    def test_only_the_columns_a_tooltip_shows_are_sent(self, small_limit, wells):
        """A GeoJSON page carried every column of the table."""
        plain = WebMap().deck_scatter(wells)
        shown = WebMap().deck_scatter(wells, name="wells").tooltip(["well"])
        assert "properties" not in _layer(plain)["data"]
        assert _layer(shown)["data"]["properties"] == {"well": ["a", "b", None, "d"]}
        assert _layer(shown)["pickable"] is True

    def test_heights_are_kept(self, small_limit):
        """A shape without one lies on the ground, as in GeoJSON."""
        places = [Point(5, 52, 100), Point(6, 52), Point(7, 52, 30)]
        table = gpd.GeoDataFrame(geometry=places, crs=4326)
        position = _layer(WebMap().deck_scatter(table))["data"]["columns"]["position"]
        assert position["size"] == 3
        numbers = np.frombuffer(b64decode(position["value"]))
        assert numbers.tolist() == [5, 52, 100, 6, 52, 0, 7, 52, 30]

    def test_a_page_of_many_points_is_much_smaller(self):
        """20,000 points with two attributes took 3.8 MB."""
        count = 20_000
        rng = np.random.default_rng(0)
        table = gpd.GeoDataFrame(
            {"v": rng.random(count), "kind": ["station"] * count},
            geometry=shapely.points(rng.random((count, 2))),
            crs=4326,
        )
        page = json.dumps(_layer(WebMap().deck_scatter(table)))
        assert len(page) < 500_000

    @pytest.mark.parametrize("odd", ["lines", "mixed"])
    def test_other_shapes_stay_geojson(self, small_limit, wells, areas, odd):
        """Only points and polygons have columns to go in."""
        rows = [*areas.geometry, *wells.geometry]
        if odd == "lines":
            rows = [shape.boundary for shape in areas.geometry]
        table = gpd.GeoDataFrame(geometry=rows, crs=4326)
        assert (
            _layer(WebMap().deck_polygons(table))["data"]["type"] == "FeatureCollection"
        )

    def test_such_a_page_is_drawn_by_our_own_script(self, small_limit, wells):
        """deck.gl takes typed arrays, which the other script does not make."""
        assert PageWriter(WebMap().deck_scatter(wells).render()).uses_own_runtime
        few = WebMap().deck_scatter(wells[:2]).render()
        assert not PageWriter(few).uses_own_runtime


class TestForAnotherPage:
    """`to_deck_spec()` hands the layers to a page that does not have our script."""

    @pytest.mark.parametrize("name", ["areas", "wells"])
    def test_a_large_table_is_geojson_again(self, name, wells, areas, monkeypatch):
        """With the shapes that a small table has, and the columns of the tooltip."""
        shown = {"areas": "size", "wells": "well"}[name]
        table = {"areas": areas, "wells": wells}[name]
        table.loc[len(table)] = {shown: table.loc[0, shown], "geometry": None}
        draw = {"areas": "deck_polygons", "wells": "deck_scatter"}[name]
        found = []
        for limit in (2, 100):
            monkeypatch.setattr(columns, "PACKED_FROM", limit)
            web_map = getattr(WebMap(), draw)(table, name="t").tooltip([shown])
            (layer,) = web_map.to_deck_spec()["layers"]
            assert layer["data"]["type"] == "FeatureCollection"
            found.append(
                [
                    (shape(each["geometry"]).wkt, each["properties"][shown])
                    for each in layer["data"]["features"]
                    if each["geometry"]
                ]
            )
        assert found[0] == found[1]

    def test_areas_of_one_part_each_are_polygons(self, small_limit):
        """No list says where a shape starts when each has one part."""
        table = gpd.GeoDataFrame(
            geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1), box(4, 0, 5, 1)], crs=4326
        )
        (layer,) = WebMap().deck_polygons(table).to_deck_spec()["layers"]
        found = [shape(each["geometry"]) for each in layer["data"]["features"]]
        assert [each.wkt for each in found] == [each.wkt for each in table.geometry]

    def test_the_points_of_a_cloud_are_rows_again(self, small_limit, wells):
        """Each with its place, its colour and what its tooltip shows."""
        web_map = WebMap().point_cloud(wells, value_column="well", scheme="categorical")
        web_map.tooltip(["well"])
        (layer,) = web_map.to_deck_spec()["layers"]
        shown = [each["properties"]["well"] for each in layer["data"]]
        assert shown == ["a", "b", None, "d"]
        assert layer["getColor"] == "@@=color"
        assert layer["data"][1]["position"] == [6.123456789, 51.987654321, 0]
        assert len(layer["data"][1]["color"]) == 4
        assert "columns" in web_map.layers[0]["data"]

    def test_nothing_of_it_is_ours_alone(self, small_limit, areas, wells):
        """No layer has a table that only our script can read."""
        web_map = WebMap().deck_polygons(areas).deck_scatter(wells).point_cloud(wells)
        spec = json.dumps(web_map.to_deck_spec())
        assert '"columns"' not in spec


class TestWhatThePageMakesOfIt:
    """The page hands deck.gl the numbers it was sent."""

    def test_points_keep_every_digit(self, small_limit, wells):
        """In 32 bits a point in the Netherlands moves by up to 20 cm."""
        layer = _layer(WebMap().deck_scatter(wells, name="wells").tooltip(["well"]))
        places, names, kind = _run(
            f"""const [layer] = DE.deckLayersFrom([{json.dumps(layer)}]);
            const {{ points, lines, polygons }} = layer.props.data;
            console.log(JSON.stringify([
              Array.from(points.positions.value), points.featureIds.value.length
                + lines.featureIds.value.length + polygons.featureIds.value.length,
              layer.constructor.name]));"""
        )
        assert places == shapely.get_coordinates(wells.geometry).ravel().tolist()
        assert (names, kind) == (4, "GeoJsonLayer")

    def test_polygons_keep_their_holes_and_parts(self, small_limit, areas):
        """Each part is a row of its own, which knows the area it belongs to."""
        layer = _layer(WebMap().deck_polygons(areas, name="areas").tooltip(["size"]))
        kind, rows = _run(
            f"""const [layer] = DE.deckLayersFrom([{json.dumps(layer)}]);
            console.log(JSON.stringify([layer.constructor.name, layer.props.data.map((row) => [
              Array.from(row.polygon.positions), row.polygon.holeIndices ?? null, row.properties.size])]));"""
        )
        assert kind == "PolygonLayer"
        assert [size for _, _, size in rows] == [1, 2, 2, 3]
        assert [holes for _, holes, _ in rows] == [[10], None, None, None]
        parts = areas.geometry.explode(index_parts=False)
        drawn = [shapely.get_coordinates(part).ravel().tolist() for part in parts]
        assert [positions for positions, _, _ in rows] == drawn

    def test_heights_reach_the_layer(self, small_limit):
        """Of points and of areas, whose holes are counted in numbers and not in corners."""
        flat = Polygon(
            box(0, 0, 4, 4).exterior.coords, [box(1, 1, 2, 2).exterior.coords]
        )
        roof = shapely.force_3d(flat, 9)
        table = gpd.GeoDataFrame(geometry=[roof, flat, flat], crs=4326)
        layer = _layer(WebMap().deck_polygons(table))
        form, (first, second) = _run(
            f"""const [layer] = DE.deckLayersFrom([{json.dumps(layer)}]);
            console.log(JSON.stringify([layer.props.positionFormat, layer.props.data.slice(0, 2).map((row) => [
              Array.from(row.polygon.positions.slice(0, 3)), row.polygon.holeIndices])]));"""
        )
        assert form == "XYZ"
        assert (first[0][2], second[0][2]) == (9, 0)
        assert first[1] == [15]
        wells = gpd.GeoDataFrame(
            geometry=[Point(5, 52, h) for h in (1, 2, 3)], crs=4326
        )
        layer = _layer(WebMap().deck_scatter(wells))
        size, places = _run(
            f"""const {{ points }} = DE.deckLayersFrom([{json.dumps(layer)}])[0].props.data;
            console.log(JSON.stringify([points.positions.size, Array.from(points.positions.value)]));"""
        )
        assert size == 3
        assert places[2::3] == [1, 2, 3]

    def test_a_row_without_a_shape_moves_no_other(self, small_limit, wells):
        """The tooltip of the last point is still its own."""
        wells.loc[1, "geometry"] = None
        layer = _layer(WebMap().deck_scatter(wells, name="wells").tooltip(["well"]))
        texts = _run(
            f"""const [layer] = DE.deckLayersFrom([{json.dumps(layer)}]);
            const tooltip = DE.deckTooltip({{ wells: "{{{{ properties.well }}}}" }});
            console.log(JSON.stringify([0, 1, 2].map((index) => tooltip({{ layer, index }}).html)));"""
        )
        assert texts == ["a", "", "d"]

    def test_a_missing_area_moves_no_tooltip(self, small_limit, areas):
        """Parts, shapes and rows of the table are counted apart."""
        areas.loc[0, "geometry"] = None
        table = gpd.GeoDataFrame(
            {"size": [1, 2, 3, 4]},
            geometry=[*areas.geometry, box(30, 0, 31, 1)],
            crs=4326,
        )
        layer = _layer(WebMap().deck_polygons(table, name="areas").tooltip(["size"]))
        sizes = _run(
            f"""const [layer] = DE.deckLayersFrom([{json.dumps(layer)}]);
            console.log(JSON.stringify(layer.props.data.map((row) => row.properties.size)));"""
        )
        assert sizes == [2, 2, 3, 4]

    def test_other_layers_take_their_columns_as_attributes(self):
        """Points of a cloud: three numbers for a place, and four bytes for a colour."""
        layer = {
            "@@type": "PointCloudLayer",
            "id": "scan",
            "data": {
                "columns": {
                    "position": columns.packed_array([[5.0, 52.0, 3.0]]),
                    "color": columns.packed_array(np.uint8([[1, 2, 3, 4]])),
                }
            },
        }
        length, position, color = _run(
            f"""const {{ length, attributes }} = DE.deckLayersFrom([{json.dumps(layer)}])[0].props.data;
            const read = ({{ value, size }}) => [value.constructor.name, size, Array.from(value)];
            console.log(JSON.stringify([length, read(attributes.getPosition), read(attributes.getColor)]));"""
        )
        assert length == 1
        assert position == ["Float64Array", 3, [5, 52, 3]]
        assert color == ["Uint8Array", 4, [1, 2, 3, 4]]

    @pytest.mark.parametrize(
        "data", [[{"position": [5, 52]}], {"type": "FeatureCollection", "features": []}]
    )
    def test_a_notebook_keeps_the_data_of_a_small_table(self, data):
        """deck.gl's own reader copies it, and an animation would send it to the graphics card for every frame."""
        layer = {"@@type": "GeoJsonLayer", "id": "t", "data": data, "getColor": "@@=c"}
        kept, read = _run(
            f"""
            Object.assign(deck, {{
              JSONConfiguration: class {{}},
              JSONConverter: class {{
                convert(spec) {{ return new GeoJsonLayer(structuredClone(spec)); }}
              }},
            }});
            const specs = [{json.dumps(layer)}];
            const read = () => DE.deckLayersFrom(specs)[0].props;
            console.log(JSON.stringify([read().data === specs[0].data, read().getColor]));"""
        )
        assert kept is True
        assert read == "@@=c"

    def test_the_numbers_are_read_once(self, small_limit, wells):
        """An animation builds its layers again for every frame."""
        layer = _layer(WebMap().deck_scatter(wells))
        same = _run(
            f"""const specs = [{json.dumps(layer)}];
            const read = () => DE.deckLayersFrom(specs)[0].props.data;
            console.log(JSON.stringify(read() === read()));"""
        )
        assert same is True
