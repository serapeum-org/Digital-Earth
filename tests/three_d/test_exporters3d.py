"""Writing a scene to geometry files, checked by opening them again."""

import logging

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

    def test_which_layer_has_to_be_clear(self, scene, tmp_path):
        """With several to choose from it is asked for, and with one it is not."""
        with pytest.raises(ValueError, match="layer="):
            scene.save(tmp_path / "x.stl")
        scene.remove_layer("ball")
        assert scene.save(tmp_path / "x.stl").is_file()
