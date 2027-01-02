"""Contour lines, block models, slices and curtains: where they are drawn, and what they show."""

import geopandas as gpd
import numpy as np
import pytest
from matplotlib.image import imsave
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString

from digitalearth.base.crs import OffLimbError
from digitalearth.base.spec import FigureSpec
from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")

#: A raster rising 10 per column, 100 m cells, its first cell centre at x=50.
RISE = np.tile(np.arange(20.0) * 10, (12, 1))
#: Three rock layers of 4 by 5 cells, with one cell missing.
ROCK = np.repeat([1.0, 2.0, 3.0], 20).reshape(3, 4, 5)


def _raster(values, epsg=32631, cell=100.0, x0=0.0, y0=1200.0):
    """Return a raster of the values."""
    geo = GeoReference(geo=(x0, cell, 0.0, y0, 0.0, -cell), epsg=epsg)
    return Dataset.from_array(values.astype("float32"), geo_ref=geo)


class TestContours:
    """`contours()`."""

    def test_lines_lie_on_the_relief_at_their_value(self):
        """At the place on the slope that has that height."""
        with Scene3D() as scene:
            scene.contours(_raster(RISE), levels=[55, 120], offset=0.0, name="c")
            lines = scene.mesh_of("c")
            assert sorted({round(float(v), 2) for v in lines["elevation"]}) == [55, 120]
            assert np.allclose(lines.points[:, 2], lines["elevation"], atol=1e-3 * 190)
            assert np.allclose(lines.points[:, 0], 50 + lines["elevation"] * 10)

    @pytest.mark.parametrize(
        "asked, expected",
        [({"interval": 50}, [50, 100, 150]), ({"levels": 3}, [47.5, 95, 142.5])],
    )
    def test_the_levels_asked_for(self, asked, expected):
        """Every multiple of an interval, or a number of them spread over the range."""
        with Scene3D() as scene:
            scene.contours(_raster(RISE), name="c", **asked)
            assert (
                sorted({float(v) for v in scene.mesh_of("c")["elevation"]}) == expected
            )

    def test_another_quantity_can_be_laid_on_a_terrain(self):
        """Rainfall has no height of its own."""
        with Scene3D() as scene:
            scene.terrain(_raster(RISE + 500))
            scene.contours(
                _raster(RISE[:, ::-1] / 10),
                levels=[9.5],
                drape=True,
                offset=0.0,
                name="c",
            )
            points = scene.mesh_of("c").points
            assert np.allclose(points[:, 2], 500 + (points[:, 0] - 50) / 10, atol=0.01)

    def test_each_level_is_labelled_once(self):
        """And the labels leave with the lines."""
        with Scene3D() as scene:
            scene.contours(_raster(RISE), levels=[50, 100], labels=True, name="c")
            assert len(scene.plotter.actors) == 2
            scene.remove_layer("c")
            assert not scene.plotter.actors

    def test_missing_cells_are_not_crossed(self):
        """No line is traced to the made-up height under a hole."""
        holed = RISE.copy()
        holed[4:8, 5:15] = np.nan
        with Scene3D() as scene:
            scene.contours(_raster(holed), levels=[95], name="c")
            assert not ((scene.mesh_of("c").points[:, 1] - 600.0).__abs__() < 100).any()

    @pytest.mark.parametrize(
        "asked, message",
        [
            ({"filled": True}, r"terrain\(bands=n\)"),
            ({"levels": 3, "interval": 5}, "at most one"),
        ],
    )
    def test_what_is_refused(self, asked, message):
        """With the way that works."""
        rise = _raster(RISE)
        with Scene3D() as scene, pytest.raises(ValueError, match=message):
            scene.contours(rise, **asked)


class TestBlocks:
    """`blocks()`."""

    def test_missing_cells_are_not_drawn(self):
        """A whole layer without values leaves the model one layer thinner."""
        rock = ROCK.copy()
        rock[2] = np.nan
        with Scene3D() as scene:
            scene.blocks(rock, name="b")
            assert scene.mesh_of("b").bounds[4:] == pytest.approx((0, 2))

    @pytest.mark.parametrize(
        "asked, height",
        [
            ({"keep": [2]}, (1, 2)),
            ({"between": (2, None)}, (1, 3)),
            ({"between": (None, 1)}, (0, 1)),
        ],
    )
    def test_only_the_cells_asked_for(self, asked, height):
        """By value, or by range with an open end."""
        with Scene3D() as scene:
            scene.blocks(ROCK, name="b", **asked)
            assert scene.mesh_of("b").bounds[4:] == pytest.approx(height)

    def test_a_class_keeps_its_colour_when_others_are_hidden(self):
        """Otherwise two views of one model cannot be compared."""
        with Scene3D() as scene:
            scene.blocks(ROCK, name="all")
            scene.blocks(ROCK, keep=[3], name="one")
            tables = [scene.actor_of(n).mapper.lookup_table for n in ("all", "one")]
            assert tables[0].scalar_range == tables[1].scalar_range
            assert set(np.unique(scene.mesh_of("one")["field"])) == {2}

    def test_a_legend_lists_the_classes(self):
        """The codes, as whole numbers."""
        with Scene3D() as scene:
            scene.blocks(ROCK, name="b")
            scale = scene.get_layer("b").symbology.encodings["color"].scale
            assert scale.categories == (1, 2, 3)

    def test_nothing_to_draw_is_reported(self):
        """As every other layer does."""
        with (
            Scene3D(strict=True) as scene,
            pytest.raises(OffLimbError, match="no cell"),
        ):
            scene.blocks(ROCK, keep=[9])


class TestSlices:
    """`slices()`."""

    @pytest.mark.parametrize(
        "axis, column, expected",
        [("x", 0, [0.5, 1.5, 2.5, 3.5]), ("z", 2, [0.25, 0.75, 1.25, 1.75])],
    )
    def test_sheets_are_spaced_evenly(self, axis, column, expected):
        """Each in the middle of its share of the cube."""
        with Scene3D() as scene:
            scene.slices(ROCK, axis=axis, count=4, name="s")
            found = np.unique(scene.mesh_of("s").points[:, column].round(4))
            assert found.tolist() == expected

    def test_sheets_at_given_places(self):
        """In world coordinates."""
        with Scene3D() as scene:
            scene.slices(ROCK, at=[0.5, 2.0], name="s")
            assert np.unique(scene.mesh_of("s").points[:, 2]).tolist() == [0.5, 2.0]

    @pytest.mark.parametrize("crs, metre", [(32631, 1.0), (4326, 1 / 111_320.0)])
    def test_a_height_is_in_metres_on_any_map(self, crs, metre):
        """As the levels are, also where the map is in degrees (#904)."""
        with Scene3D(crs=crs) as scene:
            scene.slices(ROCK, at=[1500], levels=[0, 1000, 2000], name="s")
            heights = scene.mesh_of("s").points[:, 2]
            assert heights / metre == pytest.approx(1500, rel=1e-3)

    def test_a_place_along_x_is_in_the_units_of_the_map(self):
        """Only heights are in metres where the map is in degrees."""
        with Scene3D(crs=4326) as scene:
            scene.slices(ROCK, axis="x", at=[2.0], levels=[0, 1000, 2000], name="s")
            assert np.unique(scene.mesh_of("s").points[:, 0]).tolist() == [2.0]

    def test_without_levels_a_height_is_in_the_units_of_the_cube(self):
        """The cube is drawn from 0 to 3 then, on a map in degrees too."""
        with Scene3D(crs=4326) as scene:
            scene.slices(ROCK, at=[1.5], name="s")
            assert np.unique(scene.mesh_of("s").points[:, 2]).tolist() == [1.5]

    def test_sheets_stand_across_a_path(self):
        """A path along x is crossed by sheets at right angles to it."""
        path = gpd.GeoDataFrame(geometry=[LineString([(0, 1), (4, 1)])], crs=None)
        with Scene3D() as scene:
            scene.slices(ROCK, along=path, count=2, name="s")
            points = scene.mesh_of("s").points
            assert np.unique(points[:, 0].round(4)).tolist() == [1, 3]
            assert np.ptp(points[:, 1]) == 3
            assert np.ptp(points[:, 2]) == 2

    @pytest.mark.parametrize(
        "asked", [{"axis": "t"}, {"count": 0}, {"at": [1], "along": [(0, 0), (1, 1)]}]
    )
    def test_what_is_refused(self, asked):
        """Before anything is added."""
        with Scene3D() as scene:
            with pytest.raises(ValueError, match="slices"):
                scene.slices(ROCK, **asked)
            assert not scene.layer_ids


class TestCurtain:
    """`curtain()`."""

    def test_values_hang_from_the_top_along_the_path(self):
        """The first row at the top, the first column at the start, round every corner."""
        section = np.arange(12.0).reshape(3, 4)
        with Scene3D() as scene:
            scene.curtain(
                [(0, 0), (300, 0), (300, 300)], section, top=10, bottom=-90, name="c"
            )
            mesh = scene.mesh_of("c")
            value = {
                tuple(p): v
                for p, v in zip(mesh.points.round(3).tolist(), mesh["section"])
            }
            assert value[0, 0, 10] == 0
            assert value[300, 300, 10] == 3
            assert value[0, 0, -90] == 8
            assert value[300, 300, -90] == 11
            assert value[300, 0, 10] == pytest.approx(1.5)

    def test_an_edge_can_follow_the_ground(self):
        """Heights given along the path."""
        with Scene3D() as scene:
            scene.curtain(
                [(0, 0), (100, 0)], np.zeros((2, 2)), top=[5, 25, 5], name="c"
            )
            points = scene.mesh_of("c").points
            assert points[points[:, 0] == 50][:, 2].max() == 25

    def test_a_picture_hangs_the_right_way_up(self):
        """Red at the top left of the picture is at the top of the start of the path."""
        picture = np.full((40, 40, 3), 255, "uint8")
        picture[:20, :20] = (255, 0, 0)
        with Scene3D(off_screen=True) as scene:
            scene.curtain(
                [(0, 0), (100, 0)], picture, top=100, name="c", lighting=False
            )
            scene.plotter.camera_position = [(50, -400, 50), (50, 0, 50), (0, 0, 1)]
            seen = np.asarray(
                scene.plotter.screenshot(None, return_img=True), dtype=int
            )
        red = np.argwhere((seen[..., 0] > 200) & (seen[..., 1] < 60))
        middle = np.array(seen.shape[:2]) / 2
        assert len(red)
        assert (red.mean(axis=0) < middle).all()

    def test_a_path_in_another_crs_is_reprojected(self):
        """Into the CRS of the scene it joins."""
        path = gpd.GeoDataFrame(
            geometry=[LineString([(3, 0.001), (3.01, 0.001)])], crs=4326
        )
        with Scene3D() as scene:
            scene.terrain(_raster(RISE, x0=500_000.0))
            scene.curtain(path, np.zeros((2, 2)), top=100, name="c")
            assert scene.mesh_of("c").bounds[0] == pytest.approx(500_000, abs=1)

    def test_a_picture_file_can_be_written_down_and_drawn_again(self, tmp_path):
        """The figure keeps the path of the file."""
        file = tmp_path / "section.png"
        imsave(file, np.zeros((4, 4, 3)))
        with Scene3D() as scene:
            scene.curtain([(0, 0), (9, 0)], str(file), top=5, name="c")
            written = scene.figure_spec.to_dict()
            # The line and the top are held in memory by the scene that drew them, and it lets them go when it
            # closes; only the picture is a file. So the figure is drawn again while that scene is still open.
            with Scene3D.from_figure(FigureSpec.from_dict(written)) as again:
                assert again.mesh_of("c").bounds[:2] == (0, 9)
        assert written["layers"] and "section.png" in str(written)


@pytest.mark.parametrize("between", [None, (0, 5)])
def test_a_ramp_does_not_change_with_the_cells_shown(between):
    """Two views of one model have to be comparable."""
    with Scene3D() as scene:
        scene.blocks(
            np.arange(27.0).reshape(3, 3, 3), scheme=None, between=between, name="b"
        )
        assert tuple(scene.actor_of("b").mapper.scalar_range) == (0, 26)


def test_a_picture_can_be_given_as_a_path(tmp_path):
    """As a `Path` or as text."""
    file = tmp_path / "p.png"
    imsave(file, np.zeros((4, 4, 3)))
    with Scene3D() as scene:
        scene.curtain([(0, 0), (9, 0)], file, top=5, name="c")
        assert scene.get_layer("c").symbology.props["section"] == str(file)


@pytest.mark.parametrize("shape", [(1, 4), (4, 1), (1, 1)])
def test_a_section_of_one_row_or_column_hangs_like_any_other(shape):
    """And a path in degrees gives its CRS to a scene that has none."""
    with Scene3D() as scene:
        scene.curtain(
            [(5, 50), (6, 50)], np.ones(shape), top=1000, path_crs=4326, name="c"
        )
        assert scene.display_crs == 4326
        assert (scene.mesh_of("c")["section"] == 1).all()
        assert scene.mesh_of("c").bounds[:2] == (5, 6)
