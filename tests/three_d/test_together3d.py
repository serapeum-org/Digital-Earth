"""Features of the 3-D backend used together, where each could undo another."""

import logging
import time

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.collection import DatasetCollection
from shapely.geometry import LineString, Point

from digitalearth.base.compare import compared
from digitalearth.three_d import Scene3D
from digitalearth.three_d.app.cut_controls import LayerCut

pv = pytest.importorskip("pyvista")


def _flat(height=100.0):
    """Return a flat 1 km terrain."""
    return Dataset.from_array(
        np.full((20, 20), height, dtype="float32"),
        geo_ref=GeoReference(geo=(0, 50, 0, 1000, 0, -50), epsg=32631),
    )


def _log(**columns):
    """Return one well of two layers in the middle of the terrain."""
    held = {
        "top": [0.0, 20.0],
        "bottom": [20.0, 60.0],
        "rock": ["sand", "clay"],
        **columns,
    }
    return gpd.GeoDataFrame(held, geometry=[Point(500, 500)] * 2, crs=32631)


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(300, 200)) as built:
        yield built


def _beside(scene):
    """Return the actor of a solid terrain's sides."""
    actors = [a for a in scene.plotter.actors.values() if isinstance(a, pv.Actor)]
    return next(a for a in actors if not a.pickable)


class TestSolidTerrain:
    """A terrain with a base."""

    def test_wells_show_through_it_from_the_side(self, scene):
        """When it is see-through, all of it is."""
        scene.terrain(_flat(), base=0, opacity=0.4)
        scene.boreholes(_log(), drape=True, radius=40, color="red", name="well")
        scene.view("front")
        shown = scene.screenshot().astype(int)
        scene.set_visible("well", False)
        hidden = scene.screenshot().astype(int)
        assert (np.abs(shown - hidden).sum(axis=2) > 20).sum() > 100

    def test_a_cut_hides_its_sides_too(self, scene):
        """And they are back when nothing is cut."""
        scene.terrain(_flat(), base=0, name="t")
        cut = LayerCut(scene, "t")
        cut.box[0] = (50.0, 100.0)
        cut.settle()
        assert not _beside(scene).GetVisibility()
        cut.box[0] = (0.0, 100.0)
        cut.settle()
        assert _beside(scene).GetVisibility()


class TestSpread:
    """Layers that are drawn apart."""

    @pytest.fixture
    def lifted(self, scene):
        """Return a scene whose volume is drawn 1000 above its place."""
        scene.terrain(np.zeros((9, 9)), name="ground")
        scene.volume(
            np.random.default_rng(0).random((5, 8, 8)), origin=(0, 0, 1), name="v"
        )
        scene.spread_layers(1000)
        return scene

    def test_a_dashboard_cut_stays_with_its_layer(self, lifted):
        """Before and after the gap changes."""
        cut = LayerCut(lifted, "v")
        cut.box[0] = (0.0, 50.0)
        cut.settle()
        copy = lifted.plotter.actors["v-dashboard-cut"]
        assert copy.GetBounds()[4] == pytest.approx(1001)
        lifted.spread_layers(50)
        assert copy.GetBounds()[4] == pytest.approx(51)

    @pytest.mark.parametrize(
        "cut",
        [
            lambda s: s.clip_to("v", [(0, 0), (4, 0), (4, 8), (0, 8)]),
            lambda s: s.clip_sphere("v", radius=2),
            lambda s: s.clip_plane("v"),
            lambda s: s.threshold("v"),
        ],
        ids=["clip_to", "clip_sphere", "clip_plane", "threshold"],
    )
    def test_so_does_what_the_other_tools_cut(self, lifted, cut):
        """And it comes down with it."""
        actor = cut(lifted)
        assert actor.GetBounds()[4] > 1000
        lifted.spread_layers(None)
        assert actor.GetBounds()[4] < 10

    def test_the_sphere_is_where_the_layer_is_seen(self, lifted):
        """And cuts it there, also when it is dragged."""
        actor = lifted.clip_sphere("v", radius=2)
        sphere = lifted.plotter.sphere_widgets[-1]
        assert sphere.GetCenter()[2] == pytest.approx(1003.5)
        whole = lifted.mesh_of("v").volume
        assert actor.mapper.dataset.volume < whole - 20
        sphere.SetCenter(4, 4, 1006)
        sphere.InvokeEvent("EndInteractionEvent")
        moved = lifted.plotter.actors["v-clip-sphere"]
        assert whole - 20 < moved.mapper.dataset.volume < whole - 5

    @pytest.mark.parametrize("exaggeration", [1.0, 3.0])
    def test_a_sphere_put_somewhere_is_lifted_too(self, lifted, exaggeration):
        """Its centre is given where the layer lies, not where it is seen."""
        lifted.vertical_exaggeration = exaggeration
        middle = lifted.mesh_of("v").center
        cuts = [
            lifted.clip_sphere("v", radius=2, center=center).mapper.dataset.volume
            for center in (None, middle)
        ]
        default, given = lifted.plotter.sphere_widgets[-2:]
        assert given.GetCenter() == pytest.approx(default.GetCenter())
        assert cuts[0] == pytest.approx(cuts[1])
        assert cuts[1] < lifted.mesh_of("v").volume - 1

    def test_so_is_the_plane(self, lifted):
        """With the slice it makes."""
        actor = lifted.slice_planes("v", normal="z")
        plane = lifted.plotter.plane_widgets[-1]
        assert plane.GetOrigin()[2] == pytest.approx(1003.5)
        assert actor.GetBounds()[4] == pytest.approx(1003.5)

    def test_two_slices_of_a_layer_both_follow(self, lifted):
        """One call draws one."""
        slices = [lifted.slice_planes("v", normal=axis) for axis in "xy"]
        lifted.spread_layers(None)
        assert [actor.GetBounds()[4] for actor in slices] == pytest.approx([1, 1])

    def test_a_bundle_opens_as_it_was_saved(self, scene, tmp_path):
        """With its layers apart."""
        for name, height in {"low": 0.0, "high": 10.0}.items():
            _flat(height).io.to_file(str(tmp_path / f"{name}.tif"))
            scene.terrain(str(tmp_path / f"{name}.tif"), name=name)
        scene.spread_layers(5000)
        folder = scene.save_bundle(tmp_path / "bundle")
        with Scene3D.open_bundle(folder, off_screen=True) as again:
            assert again.actor_of("high").GetBounds()[4] == pytest.approx(5010)


class _Raster:
    """A cube of 10 m cells on a projected map."""

    def __init__(self, x=500_000.0, y=5_000_000.0, cell=10.0):
        self.values = np.zeros((3, 8, 8))
        self.geotransform = (x, cell, 0.0, y, 0.0, -cell)


class TestCompare:
    """Cubes that nearly match."""

    @pytest.mark.parametrize(
        "other", [{"y": 5_000_010.0}, {"x": 500_005.0}, {"cell": 10.5}]
    )
    def test_cubes_that_are_not_in_the_same_place(self, scene, other):
        """However far from the origin of the map they are."""
        first, second = _Raster(), _Raster(**other)
        with pytest.raises(ValueError, match="same place"):
            scene.compare_volumes(first, second)

    def test_a_rounding_error_apart_is_the_same_place(self, scene):
        """As a reprojection can leave."""
        scene.compare_volumes(_Raster(), _Raster(x=500_000.000_001), name="c")
        assert scene.layer_ids == ["c"]

    @pytest.mark.parametrize("tiles", [2, 4, 8, 99])
    @pytest.mark.parametrize("shape", [(4, 4, 4), (2, 6, 6)])
    def test_both_cubes_have_their_turn(self, tiles, shape):
        """Along every axis, however many tiles are asked for."""
        whole = compared(np.zeros(shape), np.ones(shape), tiles=tiles)
        assert whole.mean() == pytest.approx(0.5, abs=0.12)
        assert not np.array_equal(whole[0], whole[-1])


class TestSplats:
    """Colours, and pages."""

    def test_ones_and_noughts_are_whole_colours(self, scene):
        """But bytes are bytes."""
        scene.gaussian_splats([[0, 0, 0]], 1.0, colors=[[1, 0, 0]], name="a")
        assert scene.mesh_of("a")["colour"][0].tolist() == [255, 0, 0, 255]
        dark = np.array([[1, 0, 0]], dtype="uint8")
        scene.gaussian_splats([[0, 0, 0]], 1.0, colors=dark, name="b")
        assert scene.mesh_of("b")["colour"][0].tolist() == [1, 0, 0, 255]

    def test_a_page_says_what_it_leaves_out(self, scene, tmp_path, caplog):
        """The browser cannot draw them."""
        scene.gaussian_splats([[0, 0, 0]], 1.0, name="scan")
        with caplog.at_level(logging.WARNING):
            scene.save(tmp_path / "page.html")
        assert "'scan'" in caplog.text

    def test_so_does_every_view_the_browser_draws(
        self, scene, tmp_path, caplog, monkeypatch
    ):
        """A scene file for it, and a live page, but not one the server draws."""
        import pyvista.trame.jupyter as trame_jupyter

        monkeypatch.setattr(trame_jupyter, "show_trame", lambda *_, **__: None)
        scene.gaussian_splats([[0, 0, 0]], 1.0, name="scan")
        views = {
            "file": lambda: scene.save(tmp_path / "scene.vtksz"),
            "client": lambda: scene.serve(mode="client"),
            "server": lambda: scene.serve(mode="server"),
        }
        named = {}
        for view, show in views.items():
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                show()
            named[view] = "'scan'" in caplog.text
        assert named == {"file": True, "client": True, "server": False}

    def test_a_hidden_scan_is_not_missed(self, scene, tmp_path, caplog):
        """The page would not show it anyway."""
        scene.gaussian_splats([[0, 0, 0]], 1.0, name="scan", visible=False)
        with caplog.at_level(logging.WARNING):
            scene.save(tmp_path / "page.html")
        assert "'scan'" not in caplog.text


class TestNamesAlongAPath:
    """`trajectories()` with names."""

    WELL = LineString([(0, 0, 0), (0, 0, -50), (0, 0, -90)])

    def test_they_can_be_listed(self, scene):
        """In a legend, in the colours they are drawn in."""
        frame = gpd.GeoDataFrame(
            {"rock": [["sand", "clay", "clay"]]}, geometry=[self.WELL]
        )
        scene.trajectories(frame, values="rock", radius=2, name="w")
        scene.legend("w")
        scale = scene.get_layer("w").symbology.encoding("color").scale
        assert set(scale.categories) == {"sand", "clay"}

    @pytest.mark.parametrize(
        "names", [["sand", None], [np.nan, "sand"], [None, "sand"]]
    )
    def test_a_path_without_a_name(self, scene, names):
        """Is drawn in the colour of what is missing."""
        beside = LineString([(9, 0, 0), (9, 0, -50)])
        frame = gpd.GeoDataFrame({"rock": names}, geometry=[self.WELL, beside])
        scene.trajectories(frame, values="rock", radius=2, name="w")
        mesh = scene.mesh_of("w")
        missing = [i for i, name in enumerate(names) if name != "sand"][0]
        assert np.isnan(mesh["value"][mesh["feature"] == missing]).all()
        assert np.isfinite(mesh["value"][mesh["feature"] != missing]).all()

    def test_a_column_called_width(self, scene):
        """Is coloured by, not overwritten by the radii."""
        frame = gpd.GeoDataFrame(
            {"width": [[1.0, 2, 3]], "r": [[5.0, 6, 7]]}, geometry=[self.WELL]
        )
        scene.trajectories(frame, values="width", radius="r", name="w")
        assert scene.mesh_of("w").get_data_range("width") == (1, 3)


def test_a_mouth_and_a_terrain_are_two_grounds(scene):
    """A depth is measured from one."""
    scene.terrain(_flat())
    log = _log(mouth=[100.0, 100.0])
    with pytest.raises(ValueError, match="collar= or drape="):
        scene.boreholes(log, collar="mouth", drape=True)


class TestSizeBudget:
    """`big_data_threshold` holds for what the new options draw."""

    @pytest.mark.parametrize(
        "draw",
        [
            lambda s, p: s.point_cloud(
                p, size_column=np.ones(len(p)), big_data_threshold=9000, name="x"
            ),
            lambda s, p: s.points(p, symbol="cube", name="x"),
        ],
        ids=["point_cloud", "points"],
    )
    def test_symbols_are_thinned(self, draw):
        """As markers are."""
        places = np.random.default_rng(0).random((5000, 3)) * 1000
        with Scene3D(off_screen=True) as scene:
            scene.big_data_threshold = 9000
            draw(scene, places)
            assert 1000 < scene.mesh_of("x").n_cells <= 9000

    def test_levels_that_follow_the_ground_are_thinned_first(self, scene):
        """So the work stays near the budget, and not near the whole model."""
        import tracemalloc

        ground = np.random.default_rng(0).random((160, 160)) * 50
        edges = np.append(
            np.linspace(0, 1000, 20), 1004
        )  # one thin level asks for many even steps
        levels = ground + edges[:, None, None]
        cube = np.broadcast_to(np.arange(20.0)[:, None, None], (20, 160, 160)).copy()
        tracemalloc.start()
        scene.volume(cube, levels=levels, big_data_threshold=20_000, name="v")
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert scene.mesh_of("v").n_cells <= 20_000
        assert peak < 12 * cube.nbytes

    def test_many_dashes_are_quick(self, scene):
        """A long road has thousands."""
        road = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (20_000, 0)])])
        start = time.perf_counter()
        scene.lines(road, dash=(1, 1), name="r")
        assert scene.mesh_of("r").n_cells == 10_000
        assert time.perf_counter() - start < 5


def test_heights_per_cell_do_not_follow_a_reprojection(scene):
    """They belong to the cells the caller had."""
    steps = DatasetCollection.from_files(["examples/data/acc4000.tif"] * 2)
    levels = np.broadcast_to(np.arange(3.0)[:, None, None] * 1000, (3, 13, 14))
    scene.display_crs = 3857
    with pytest.raises(ValueError, match="reproject"):
        scene.volume(steps, levels=levels)
    with pytest.raises(ValueError, match="reproject"):
        scene.compare_volumes(steps, steps, levels=levels)


def test_a_list_of_three_is_a_field_and_a_tuple_its_parts(scene):
    """As it was before parts could be given."""
    field = np.zeros((3, 5, 5, 3))
    field[..., 0] = 1
    scene.streamlines(field.tolist(), seeds=[[0.5, 2, 1]], name="s")
    assert scene.mesh_of("s").bounds[1] > 3.8
