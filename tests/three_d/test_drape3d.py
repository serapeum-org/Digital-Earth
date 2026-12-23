"""Flat layers laid on a terrain: they follow the drawn surface, and say so when a terrain hides them."""

import logging

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, Point, Polygon, box

from digitalearth.three_d import Scene3D
from digitalearth.three_d.core import placement

pytest.importorskip("pyvista")

FIELD = Polygon([(120, 220), (620, 260), (560, 710), (140, 640)])


def _hill(height=100.0, shift=0.0):
    """Return a 1 km terrain that rises to the east and starts `height` metres up."""
    x = np.arange(20) * 50.0
    return Dataset.from_array(
        np.tile(height + shift + x / 5, (20, 1)).astype("float32"),
        geo_ref=GeoReference(geo=(0.0, 50.0, 0.0, 1000.0, 0.0, -50.0), epsg=32631),
    )


def _slope(x):
    """Return the terrain's height at `x`, between the cell centres it is drawn from."""
    return 100 + (np.asarray(x) - 25) / 5


def _frame(*geometries):
    """Return features on the terrain, with a value and a name."""
    count = len(geometries)
    return gpd.GeoDataFrame(
        {"v": np.arange(count, dtype=float), "name": [f"n{i}" for i in range(count)]},
        geometry=list(geometries),
        crs=32631,
    )


LAYERS = {
    "points": lambda s, **k: s.points(_frame(Point(300, 400), Point(710, 520)), **k),
    "lines": lambda s, **k: s.lines(_frame(LineString([(100, 100), (900, 800)])), **k),
    "polygons": lambda s, **k: s.polygons(_frame(FIELD), **k),
    "choropleth": lambda s, **k: s.choropleth(_frame(FIELD), column="v", **k),
    "labels": lambda s, **k: s.labels(_frame(Point(300, 400)), column="name", **k),
    "text": lambda s, **k: s.text(300, 400, "here", crs=32631, **k),
}


def _points(scene, layer_id):
    """Return a drawn layer's vertices."""
    return np.asarray(scene.mesh_of(layer_id).points)


class TestDraping:
    """`drape=` and `offset=`."""

    @pytest.mark.parametrize("name", LAYERS)
    @pytest.mark.parametrize("terrain_first", [True, False])
    def test_every_vertex_lies_on_the_slope(self, name, terrain_first):
        """At the height of the terrain under it plus the offset, whichever was added first."""
        with Scene3D() as scene:
            if terrain_first:
                scene.terrain(_hill())
            LAYERS[name](scene, drape=True, offset=7.0, name="flat")
            if not terrain_first:
                scene.terrain(_hill())
            points = _points(scene, "flat")
            assert np.allclose(points[:, 2], _slope(points[:, 0]) + 7, atol=0.01)

    def test_a_draped_field_is_cut_no_finer_than_the_terrain(self):
        """A field of 20 ha over 50 m cells needs a few hundred triangles, not half a million."""
        with Scene3D() as scene:
            scene.terrain(_hill())
            LAYERS["polygons"](scene, drape=True, name="field")
            assert 20 < scene.mesh_of("field").n_cells < 1000

    def test_a_layer_follows_a_terrain_that_is_replaced(self):
        """As it is on each frame of an animation."""
        with Scene3D() as scene:
            scene.terrain(_hill(), name="dem")
            LAYERS["points"](scene, drape="dem", offset=0.0, name="flat")
            before = _points(scene, "flat")[:, 2].copy()
            scene.remove_layer("dem")
            assert _points(scene, "flat")[:, 2].tolist() == [0, 0]
            scene.terrain(_hill(shift=500.0), name="dem")
            assert np.allclose(_points(scene, "flat")[:, 2] - before, 500)

    def test_the_named_terrain_is_the_one_followed(self):
        """Not the last one added."""
        with Scene3D() as scene:
            scene.terrain(_hill(), name="ground")
            scene.terrain(_hill(1000.0), name="roof")
            LAYERS["points"](scene, drape="ground", offset=0.0, name="low")
            LAYERS["points"](scene, drape=True, offset=0.0, name="high")
            gap = _points(scene, "high")[:, 2] - _points(scene, "low")[:, 2]
            assert np.allclose(gap, 900)

    def test_what_lies_outside_the_terrain_is_left_out(self):
        """A marker off the edge has no height, and a line stops where the terrain does."""
        with Scene3D() as scene:
            scene.terrain(_hill())
            scene.points(
                _frame(Point(300, 400), Point(5000, 400)), drape=True, name="p"
            )
            scene.lines(
                _frame(LineString([(500, 500), (5000, 500)])), drape=True, name="l"
            )
            assert len(_points(scene, "p")) == 1
            assert 900 < _points(scene, "l")[:, 0].max() <= 975

    def test_a_hole_in_the_terrain_carries_nothing(self):
        """Its made-up floor is not ground: a line stops at one side and goes on at the other."""
        heights = np.full((20, 20), 300.0, "float32")
        heights[:, 8:12] = np.nan
        holed = Dataset.from_array(
            heights,
            geo_ref=GeoReference(geo=(0.0, 50.0, 0.0, 1000.0, 0.0, -50.0), epsg=32631),
        )
        with Scene3D() as scene:
            scene.terrain(holed)
            scene.points(_frame(Point(200, 500), Point(500, 500)), drape=True, name="p")
            scene.lines(
                _frame(LineString([(100, 500), (900, 500)])), drape=True, name="l"
            )
            assert len(_points(scene, "p")) == 1
            across = _points(scene, "l")[:, 0]
            assert not ((across > 380) & (across < 620)).any()
            assert across.max() > 850
            assert scene.mesh_of("l").n_cells == 2

    def test_an_offset_is_in_metres_on_a_geographic_map(self):
        """The terrain's metres are drawn as degrees there, and the offset with them."""
        flat = Dataset.from_array(
            np.full((10, 10), 1000.0, "float32"),
            geo_ref=GeoReference(geo=(5.0, 0.1, 0.0, 50.0, 0.0, -0.1), epsg=4326),
        )
        point = gpd.GeoDataFrame(geometry=[Point(5.5, 49.5)], crs=4326)
        with Scene3D() as scene:
            scene.terrain(flat)
            scene.points(point, drape=True, offset=500.0, name="p")
            assert _points(scene, "p")[0, 2] == pytest.approx(1500 / 111_320, rel=1e-4)

    def test_a_layer_that_is_no_ground_is_refused(self):
        """A layer of points has no surface to lie on."""
        with Scene3D() as scene:
            LAYERS["points"](scene, name="p")
            with pytest.raises(ValueError, match="only a terrain or a mesh"):
                LAYERS["lines"](scene, drape="p")


class TestHiddenUnderATerrain:
    """What a scene says when the relief hides a flat layer."""

    @pytest.mark.parametrize("terrain_first", [True, False])
    def test_it_is_reported_once(self, terrain_first, caplog):
        """By name, with the keyword that fixes it."""
        with caplog.at_level(logging.WARNING), Scene3D() as scene:
            if terrain_first:
                scene.terrain(_hill())
            LAYERS["lines"](scene, name="roads")
            if not terrain_first:
                scene.terrain(_hill())
            scene.set_visible("roads", False)
            scene.set_visible("roads", True)
        told = [
            r.getMessage() for r in caplog.records if "drape=True" in r.getMessage()
        ]
        assert len(told) == 1
        assert "'roads'" in told[0]

    @pytest.mark.parametrize("how", ["draped", "above", "beside"])
    def test_a_layer_that_can_be_seen_is_not_reported(self, how, caplog):
        """Draped, lifted over the relief, or away from it."""
        with caplog.at_level(logging.WARNING), Scene3D() as scene:
            scene.terrain(_hill())
            if how == "beside":
                scene.points(_frame(Point(5000, 5000)))
            else:
                LAYERS["points"](
                    scene, **{"drape": True} if how == "draped" else {"offset": 900.0}
                )
        assert not [r for r in caplog.records if "drape" in r.getMessage()]


class TestPoles:
    """`labels(pole=True)`."""

    def test_a_pole_joins_the_label_to_the_ground(self):
        """And goes when the label does."""
        with Scene3D() as scene:
            scene.terrain(_hill())
            before = len(scene.plotter.actors)
            LAYERS["labels"](scene, drape=True, offset=80.0, pole=True, name="towns")
            pole = list(scene.plotter.actors.values())[-1]
            low, high = pole.bounds[4:6]
            assert (low, high) == pytest.approx(
                (_slope(300), _slope(300) + 80), abs=0.01
            )
            scene.set_visible("towns", False)
            assert not pole.GetVisibility()
            scene.remove_layer("towns")
            assert len(scene.plotter.actors) == before

    def test_removing_a_graticule_takes_its_labels(self):
        """They used to stay behind."""
        with Scene3D() as scene:
            scene.graticule(bbox=(0, 0, 10, 10), name="grid")
            scene.remove_layer("grid")
            assert not scene.plotter.actors


class TestMarkersInThePicture:
    """A marker on a slope is seen whole, and one behind a hill is not seen."""

    @staticmethod
    def _red(place, position, target, **lift):
        """Return how many red pixels one marker leaves."""
        x = np.linspace(-3, 3, 60)
        heights = 400 * np.exp(-(x[None] ** 2) - x[:, None] ** 2)
        hill = Dataset.from_array(
            heights.astype("float32"),
            geo_ref=GeoReference(geo=(0.0, 50.0, 0.0, 3000.0, 0.0, -50.0), epsg=32631),
        )
        with Scene3D(off_screen=True, window_size=(300, 240)) as scene:
            scene.terrain(hill, cmap="gray", show_scalar_bar=False)
            scene.points(
                _frame(Point(*place)), drape=True, size=16, color="red", **lift
            )
            scene.plotter.camera_position = [position, target, (0, 0, 1)]
            seen = scene.screenshot()[..., :3].astype(int)
        return ((seen[..., 0] > 150) & (seen[..., 1] < 80)).sum()

    def test_on_a_slope_it_is_whole(self):
        """As large as one floating well clear of the ground."""
        view = (1500, 1000), (1500, -2500, 2500), (1500, 1500, 0)
        assert self._red(*view) == self._red(*view, offset=200) > 0

    def test_behind_a_hill_it_is_hidden(self):
        """Seen from low down on the other side."""
        assert self._red((1500, 2100), (1500, -2500, 120), (1500, 1500, 100)) == 0


class TestGroundThatComesAndGoes:
    """A draped layer finds its ground again."""

    def test_a_layer_that_missed_one_terrain_lies_on_the_next(self):
        """The road is beside the first and across the second."""
        road = _frame(LineString([(100, 500), (900, 500)]))
        beside = Dataset.from_array(
            np.full((5, 5), 9.0, "float32"),
            geo_ref=GeoReference(
                geo=(9000.0, 50.0, 0.0, 9000.0, 0.0, -50.0), epsg=32631
            ),
        )
        with Scene3D() as scene:
            scene.lines(road, drape=True, offset=0, name="road")
            scene.terrain(beside, name="t")
            assert "road" not in scene.renderer.drawn
            scene.remove_layer("t")
            scene.terrain(_hill(), name="t")
            points = _points(scene, "road")
            assert np.allclose(points[:, 2], _slope(points[:, 0]), atol=0.01)

    def test_a_draped_layer_is_not_reported_as_hidden(self, caplog):
        """However briefly it lay at height 0."""
        with caplog.at_level(logging.WARNING), Scene3D() as scene:
            LAYERS["lines"](scene, drape=True, name="road")
            scene.terrain(_hill())
        assert "relief hides it" not in caplog.text

    @staticmethod
    def _beside():
        """Return a terrain that none of the layers reach."""
        geo = (9000.0, 50.0, 0.0, 9000.0, 0.0, -50.0)
        return Dataset.from_array(
            np.full((5, 5), 9.0, "float32"), geo_ref=GeoReference(geo=geo, epsg=32631)
        )

    def test_several_layers_are_each_drawn_once(self):
        """On the terrain that reaches them, and none stays when they are removed."""
        with Scene3D() as scene:
            for number in range(3):
                road = _frame(LineString([(100, 300 + number), (900, 300)]))
                scene.lines(road, drape=True, name=f"road {number}")
            for ground in (self._beside(), _hill(), self._beside(), _hill()):
                if "t" in scene.layer_ids:
                    scene.remove_layer("t")
                scene.terrain(ground, name="t", show_scalar_bar=False)
            assert len(scene.plotter.actors) == 4
            for name in list(scene.layer_ids):
                scene.remove_layer(name)
            assert not scene.plotter.actors

    def test_a_layer_beside_its_terrain_is_reported_once(self, caplog):
        """Not again for every other layer, and by its reason."""
        road = _frame(LineString([(100, 500), (900, 500)]))
        with caplog.at_level(logging.WARNING), Scene3D() as scene:
            scene.lines(road, drape=True, name="road")
            scene.terrain(self._beside(), name="t")
            for _ in range(3):
                scene.point_cloud(np.eye(3) + 9000)
        told = [r.message for r in caplog.records if "nothing drawn" in r.message]
        assert len(told) == 1
        assert "no line lies over the terrain" in told[0]

    @pytest.mark.parametrize(
        "how, message",
        [
            ("points", "no point lies over the terrain"),
            ("polygons", "lies over the terrain"),
            ("text", "off the terrain"),
        ],
    )
    def test_what_lies_beside_the_terrain_is_skipped(self, how, message, caplog):
        """With the reason."""
        with caplog.at_level(logging.WARNING), Scene3D() as scene:
            scene.terrain(self._beside(), name="t")
            if how == "points":
                scene.points(_frame(Point(1, 1)), drape=True)
            elif how == "polygons":
                scene.polygons(_frame(box(0, 0, 9, 9)), drape=True)
            else:
                scene.text(1, 1, "here", drape=True)
            assert scene.layer_ids == ["t"]
        assert message in caplog.text

    def test_a_fill_half_over_the_terrain_is_cut_off_there(self, monkeypatch, caplog):
        """And says so when it has to be coarser than the relief."""
        monkeypatch.setattr(placement, "_DRAPE_TRIANGLES", 300)
        with caplog.at_level(logging.WARNING), Scene3D() as scene:
            scene.terrain(_hill(), name="t")
            reach = scene.mesh_of("t").bounds
            half = _frame(box(500, 100, 1500, 900))
            scene.polygons(half, drape=True, offset=0, name="p")
            drawn = scene.mesh_of("p").bounds
        assert drawn[0] == pytest.approx(500)
        assert drawn[1] <= reach[1] + 1e-6
        assert drawn[4] > 0
        assert "coarser than the terrain" in caplog.text
