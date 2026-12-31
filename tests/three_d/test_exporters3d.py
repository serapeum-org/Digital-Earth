"""Writing a scene to geometry files, checked by opening them again."""

import logging
import warnings

import numpy as np
import pytest

from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")


@pytest.fixture
def scene():
    """Yield a relief beside a red ball."""
    with Scene3D(off_screen=True) as built:
        relief = np.add.outer(np.arange(6.0), np.arange(5.0))
        built.terrain(relief, name="relief", z_exaggeration=3, show_scalar_bar=False)
        built.add_mesh(pv.Sphere(center=(20, 0, 0)), color="red", name="ball")
        yield built


class TestGlb:
    """`save("x.glb")`."""

    def test_it_opens_again_with_every_layer(self, scene, tmp_path):
        """In VTK's own reader, at the places it was written from; glTF has y up, so north is -z there."""
        file = scene.save(tmp_path / "scene.glb")
        assert file.read_bytes()[:4] == b"glTF"
        read = pv.read(file)
        bounds = read.combine().bounds
        assert bounds[5] == pytest.approx(20.5, abs=0.05)
        assert bounds[3] == pytest.approx(27, abs=0.05)

    def test_it_can_be_imported_as_a_model(self, scene, tmp_path):
        """By the tier that wrote it."""
        file = scene.save(tmp_path / "scene.glb")
        with Scene3D(off_screen=True) as other:
            assert other.import_model(str(file)) is not None


class TestOneLayer:
    """`.stl`, `.ply` and `.vtp`."""

    @pytest.mark.parametrize("suffix", [".stl", ".ply", ".vtp"])
    def test_the_surface_of_a_layer_is_written(self, scene, tmp_path, suffix):
        """In true heights, whatever the view exaggerates."""
        read = pv.read(scene.save(tmp_path / f"relief{suffix}", layer="relief"))
        assert read.bounds == pytest.approx((0, 4, 0, 5, 0, 9), abs=0.01)
        assert read.area == pytest.approx(scene.mesh_of("relief").area, rel=0.01)

    def test_values_or_colours_are_kept_where_they_can_be(
        self, scene, tmp_path, caplog
    ):
        """And said to be lost where they cannot."""
        with caplog.at_level(logging.WARNING):
            values = pv.read(scene.save(tmp_path / "a.vtp", layer="relief"))
            painted = pv.read(scene.save(tmp_path / "a.ply", layer="relief"))
            assert not caplog.records
            scene.save(tmp_path / "a.stl", layer="relief")
        assert values.get_data_range("elevation") == (0, 9)
        assert len(np.unique(painted["RGB"], axis=0)) > 5
        assert "hold no colours" in caplog.text

    def test_a_layer_of_one_colour_is_written_without_a_word(
        self, scene, tmp_path, caplog
    ):
        """There is nothing to lose."""
        with caplog.at_level(logging.WARNING):
            scene.save(tmp_path / "ball.stl", layer="ball")
        assert not caplog.records

    @pytest.mark.parametrize("suffix", [".stl", ".ply", ".vtp"])
    def test_nothing_deprecated_is_called(self, scene, tmp_path, suffix):
        """A warning would be shown to whoever saves a layer, and what it is about is removed later."""
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            scene.save(tmp_path / f"ball{suffix}", layer="ball")
        # VTK calls something NumPy has deprecated, which is not ours to change.
        ours = [each for each in said if "PyVista" in each.category.__name__]
        assert [str(each.message) for each in ours] == []

    def test_which_layer_has_to_be_clear(self, scene, tmp_path):
        """With several to choose from it is asked for, and with one it is not."""
        with pytest.raises(ValueError, match="layer="):
            scene.save(tmp_path / "x.stl")
        scene.remove_layer("ball")
        assert scene.save(tmp_path / "x.stl").is_file()


class TestMissingCells:
    """A terrain with holes is written with its holes."""

    @pytest.fixture
    def holed(self):
        """Yield a 19 by 19 terrain with a hole of 10 by 10 points."""
        heights = np.add.outer(np.arange(20.0), np.arange(20.0))
        heights[5:15, 5:15] = np.nan
        with Scene3D(off_screen=True) as scene:
            scene.terrain(heights, name="t", show_scalar_bar=False)
            yield scene

    @pytest.mark.parametrize("suffix", [".ply", ".stl", ".vtp"])
    def test_the_hole_is_left_open(self, holed, tmp_path, suffix):
        """The 11 by 11 cells that touch it are gone."""
        read = pv.read(holed.save(tmp_path / f"t{suffix}"))
        flat = read.copy()
        flat.points[:, 2] = 0
        assert flat.area == pytest.approx(19 * 19 - 11 * 11)

    def test_a_real_raster_with_gaps_can_be_written(self, tmp_path):
        """Half of this one has no data."""
        with Scene3D(off_screen=True) as scene:
            scene.terrain("examples/data/acc4000.tif")
            assert pv.read(scene.save(tmp_path / "r.ply")).n_cells > 20

    def test_a_missing_value_gets_the_colour_it_is_drawn_in(self, tmp_path):
        """A curtain keeps its cells where it has no value."""
        section = np.ones((4, 6))
        section[1:3, 2:4] = np.nan
        with Scene3D(off_screen=True) as scene:
            scene.curtain([(0, 0), (9, 0)], section, top=5, name="c", nan_color="red")
            painted = pv.read(scene.save(tmp_path / "c.ply"))["RGB"]
        assert (painted == [255, 0, 0]).all(axis=1).any()


class TestWhatAFileCanHold:
    """A layer goes only into a file that holds what it is made of."""

    @pytest.mark.parametrize("suffix", [".ply", ".stl"])
    def test_lines_are_refused(self, tmp_path, suffix):
        """These files would keep loose points, or nothing."""
        with Scene3D(off_screen=True) as scene:
            scene.contours(np.add.outer(np.arange(9.0), np.arange(9.0)), name="c")
            with pytest.raises(
                ValueError, match="has lines and no surface.*; .vtp can"
            ):
                scene.save(tmp_path / f"c{suffix}")
            assert pv.read(scene.save(tmp_path / "c.vtp")).n_lines > 0

    def test_colours_given_per_cell_or_as_they_are(self, tmp_path):
        """Both reach the vertices of a `.ply`."""
        flat = pv.Plane(i_resolution=2, j_resolution=1).triangulate()
        flat.cell_data["v"] = np.arange(flat.n_cells) * 1.0
        painted = pv.Plane(i_resolution=2, j_resolution=1).triangulate()
        painted.point_data["rgb"] = np.full((painted.n_points, 3), 77, "uint8")
        with Scene3D(off_screen=True) as scene:
            scene.add_mesh(flat, scalars="v", cmap="gray", name="cells")
            scene.add_mesh(painted, scalars="rgb", rgb=True, name="colours")
            cells = pv.read(scene.save(tmp_path / "a.ply", layer="cells"))["RGB"]
            colours = pv.read(scene.save(tmp_path / "b.ply", layer="colours"))["RGB"]
        assert len(np.unique(cells[:, 0])) > 1
        assert (colours == 77).all()
