"""Two volumes in one, and layers spread apart."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import Point

from digitalearth.base.compare import compared
from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")

ONES, TWOS = np.full((4, 4, 4), 1.0), np.full((4, 4, 4), 2.0)


class _Raster:
    """A cube on the map."""

    def __init__(self, value, shape=(4, 4, 4), x0=0.0):
        self.values = np.full(shape, float(value))
        self.geotransform = (x0, 100.0, 0.0, 400.0, 0.0, -100.0)


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        yield built


class TestCompareVolumes:
    """`compare_volumes()`."""

    def test_a_checkerboard_takes_turns(self, scene):
        """Two to a side here, starting with the first cube."""
        scene.compare_volumes(ONES, TWOS, tiles=2, name="c")
        mesh = scene.mesh_of("c")
        at = mesh.cell_centers().points // 2
        assert np.array_equal(mesh["field"], 1 + at.sum(axis=1) % 2)

    def test_a_blend(self, scene):
        """A quarter of the second."""
        scene.compare_volumes(ONES, TWOS, mode="blend", share=0.25, name="c")
        assert np.allclose(scene.mesh_of("c")["field"], 1.25)

    def test_the_difference(self, scene):
        """The second less the first, in colours centred on none."""
        scene.compare_volumes(TWOS, ONES, mode="difference", name="c")
        assert np.allclose(scene.mesh_of("c")["field"], -1)
        table = scene.actor_of("c").mapper.lookup_table
        assert table.scalar_range == (-1, 1)

    def test_it_is_a_volume_like_any_other(self, scene):
        """On the map, with levels, and styled the same way."""
        scene.compare_volumes(
            _Raster(1),
            _Raster(2),
            levels=[0, 10, 30, 60, 100],
            opacity="linear",
            name="c",
        )
        assert scene.get_layer("c").kind == "volume"
        assert scene.mesh_of("c").bounds == pytest.approx((0, 400, 0, 400, 0, 100))

    def test_a_missing_cell_is_missing_in_either(self):
        """There is nothing to compare."""
        gap = ONES.copy()
        gap[0, 0, 0] = np.nan
        for mode in ("blend", "difference"):
            assert np.isnan(compared(TWOS, gap, mode)[0, 0, 0])

    @pytest.mark.parametrize(
        ("second", "asked", "message"),
        [
            (np.ones((2, 4, 4)), {}, "same shape"),
            (_Raster(2, x0=50.0), {}, "same place"),
            (TWOS, {"mode": "swipe"}, "checkerboard"),
            (TWOS, {"mode": "blend", "share": 2}, "share="),
            (TWOS, {"tiles": 0}, "tiles="),
        ],
    )
    def test_what_is_refused(self, scene, second, asked, message):
        """Cubes that do not match, and settings that mean nothing."""
        first = _Raster(1) if hasattr(second, "geotransform") else ONES
        with pytest.raises(ValueError, match=message):
            scene.compare_volumes(first, second, **asked)


def _flat(height):
    """Return a flat terrain."""
    return Dataset.from_array(
        np.full((10, 10), float(height), dtype="float32"),
        geo_ref=GeoReference(geo=(0, 10, 0, 100, 0, -10), epsg=32631),
    )


def _height(scene, layer_id):
    """Return the middle height at which a layer is shown."""
    return round(float(np.mean(scene.actor_of(layer_id).GetBounds()[4:])), 3)


class TestSpreadLayers:
    """`spread_layers()`."""

    @pytest.fixture
    def strata(self, scene):
        """Return a scene of three beds, added out of order."""
        for name, height in {"middle": 20, "top": 30, "bottom": 10}.items():
            scene.terrain(_flat(height), name=name)
        return scene

    def test_the_lowest_stays_and_the_others_rise(self, strata):
        """By one gap more each."""
        strata.spread_layers(100)
        assert [_height(strata, n) for n in ("bottom", "middle", "top")] == [
            10,
            120,
            230,
        ]

    def test_the_data_does_not_move(self, strata):
        """Only what is shown does, and it can be put back."""
        strata.spread_layers(100)
        assert strata.mesh_of("top").bounds[4] == 30
        strata.spread_layers(None)
        assert _height(strata, "top") == 30

    def test_an_order_of_your_own(self, strata):
        """A layer that is not named stays."""
        strata.spread_layers(100, layers=["top", "bottom"])
        assert [_height(strata, n) for n in ("top", "bottom", "middle")] == [
            30,
            110,
            20,
        ]

    def test_what_lies_on_a_layer_goes_with_it(self, strata):
        """With its label."""
        town = gpd.GeoDataFrame({"n": ["x"]}, geometry=[Point(50, 50)], crs=32631)
        strata.points(town, drape="top", offset=0, name="town")
        strata.labels(town, "n", drape="top", offset=0, name="label")
        strata.spread_layers(100)
        assert _height(strata, "town") == 230
        hung = strata.renderer._anchors["label"][0][0]
        assert hung.points[0, 2] == pytest.approx(230)

    def test_a_layer_added_later_takes_its_place(self, strata):
        """And the ones above make room."""
        strata.spread_layers(100)
        strata.terrain(_flat(25), name="new")
        assert [_height(strata, n) for n in ("new", "top")] == [225, 330]

    def test_the_exaggeration_applies_to_the_gap(self, strata):
        """It is a height like any other."""
        strata.vertical_exaggeration = 2
        strata.spread_layers(100)
        strata.points(np.array([[50, 50]]), name="p")
        strata.view("front")
        found = strata.screenshot()
        assert np.ptp(found[..., :3].astype(int)) > 60
        assert _height(strata, "top") == 660
        strata.vertical_exaggeration = 1
        assert _height(strata, "top") == 330

    def test_hovering_reports_the_height_of_the_data(self, strata):
        """Not the one it was moved to."""
        strata.spread_layers(100)
        strata.view("top")
        found = strata.what_is_at(100, 100)
        assert found["layer"] == "top"
        assert found["height"] == pytest.approx(30)

    def test_a_placed_model_keeps_its_place(self, strata, tmp_path):
        """And rises from there."""
        file = tmp_path / "box.stl"
        pv.Cube().triangulate().save(file)
        strata.import_model(file, name="box")
        strata.place_model(
            "box", np.array([[1, 0, 0, 50], [0, 1, 0, 50], [0, 0, 1, 40], [0, 0, 0, 1]])
        )
        strata.spread_layers(100)
        assert _height(strata, "box") == 340

    @pytest.mark.parametrize(
        ("gap", "asked", "error"),
        [(-5, {}, ValueError), (5, {"layers": ["nope"]}, KeyError)],
    )
    def test_what_is_refused(self, strata, gap, asked, error):
        """A gap below 0, and a layer there is not."""
        with pytest.raises(error):
            strata.spread_layers(gap, **asked)

    def test_a_globe_has_no_layers_to_spread(self, scene):
        """Its layers are raised with `offset=`."""
        scene.globe_points([0.0], [0.0])
        with pytest.raises(ValueError, match="offset="):
            scene.spread_layers(1)
