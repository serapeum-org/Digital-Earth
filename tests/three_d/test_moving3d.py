"""Flow textures on a surface, animated glTF models, and pages that hold an animation."""

import base64
import json
import logging
import re

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

from digitalearth.base.spec import FigureSpec
from digitalearth.three_d import Scene3D
from digitalearth.three_d.render import animated_page

pv = pytest.importorskip("pyvista")


def _raster(values, epsg=32631):
    """Return a raster of 100 m cells."""
    geo = GeoReference(geo=(0.0, 100.0, 0.0, 1000.0, 0.0, -100.0), epsg=epsg)
    return Dataset.from_array(np.asarray(values, dtype="float32"), geo_ref=geo)


class TestFlowTexture:
    """`flow_texture()`."""

    def test_colours_are_on_the_right_side_of_the_map(self):
        """The fast north-west of a raster is bright at the top left of the picture."""
        speed = np.full((10, 10), 1.0)
        speed[:5, :5] = 10
        with Scene3D(off_screen=True, window_size=(200, 200)) as scene:
            scene.flow_texture(
                _raster(speed), _raster(speed * 0), cmap="gray", contrast=0
            )
            scene.view("top")
            seen = scene.plotter.screenshot(None, return_img=True)[..., 0].astype(int)
        inside = seen[60:140, 60:140]
        assert inside[:30, :30].mean() > 240
        assert inside[50:, 50:].mean() < 15

    def test_it_lies_on_a_relief_and_carries_other_layers(self):
        """At the heights of the relief."""
        hill = np.tile(np.arange(10.0) * 5, (10, 1))
        flow = _raster(np.ones((10, 10)))
        with Scene3D() as scene:
            scene.flow_texture(flow, flow, elevation=_raster(hill), name="f")
            assert scene.mesh_of("f").bounds[4:] == pytest.approx((0, 45))
            scene.points(np.array([[500, 500]]), drape=True, offset=0, name="p")
            assert scene.mesh_of("p").points[0, 2] == pytest.approx(22.5)

    def test_missing_flow_is_a_hole(self):
        """As no-data is in a terrain."""
        u = np.ones((10, 10))
        u[3:7, 3:7] = np.nan
        with Scene3D() as scene:
            scene.flow_texture(u, np.ones((10, 10)), name="f")
            hidden = scene.mesh_of("f").point_data["vtkGhostType"]
            assert np.count_nonzero(hidden) == 16

    def test_what_is_refused(self):
        """Grids that differ, a contrast out of range, and a flow in another CRS."""
        other, flow = np.ones((4, 4)), np.ones((5, 5))
        away = _raster(np.ones((10, 10)), 4326)
        with Scene3D(crs=32631) as scene:
            with pytest.raises(ValueError, match="one grid"):
                scene.flow_texture(flow, other)
            with pytest.raises(ValueError, match="contrast"):
                scene.flow_texture(flow, flow, contrast=2)
            with pytest.raises(ValueError, match="its own CRS"):
                scene.flow_texture(away, away)


@pytest.fixture
def crane(tmp_path):
    """Return a glTF file with a part that moves 10 along x in a second, then 5 up y, beside one that stays."""
    import pyvista as pv

    cube = pv.Cube().triangulate()
    blobs = [
        np.asarray(cube.points, "float32").tobytes(),
        cube.regular_faces.astype("uint32").tobytes(),
        np.array([0, 1, 2], "float32").tobytes(),
        np.array([[0, 0, 0], [10, 0, 0], [10, 5, 0]], "float32").tobytes(),
    ]
    starts = np.cumsum([0, *map(len, blobs)])
    uri = (
        "data:application/octet-stream;base64,"
        + base64.b64encode(b"".join(blobs)).decode()
    )
    counts = [
        (5126, cube.n_points, "VEC3"),
        (5125, 36, "SCALAR"),
        (5126, 3, "SCALAR"),
        (5126, 3, "VEC3"),
    ]
    accessors = [
        {"bufferView": i, "componentType": kind, "count": count, "type": shape}
        for i, (kind, count, shape) in enumerate(counts)
    ]
    accessors[0] |= {"min": [-0.5] * 3, "max": [0.5] * 3}
    accessors[2] |= {"min": [0], "max": [2]}
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"mesh": 0}, {"mesh": 0, "translation": [0, 0, -5]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": int(starts[-1]), "uri": uri}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": int(starts[i]), "byteLength": len(blob)}
            for i, blob in enumerate(blobs)
        ],
        "accessors": accessors,
        "animations": [
            {
                "name": "swing",
                "samplers": [{"input": 2, "output": 3, "interpolation": "LINEAR"}],
                "channels": [
                    {"sampler": 0, "target": {"node": 0, "path": "translation"}}
                ],
            }
        ],
    }
    file = tmp_path / "crane.gltf"
    file.write_text(json.dumps(document))
    return str(file)


class TestAnimatedModel:
    """`model_animations()` and `pose_model()`."""

    def test_a_part_moves_and_the_rest_stays(self, crane):
        """To where it is at each moment, and round again after the end."""
        with Scene3D(off_screen=True) as scene:
            scene.import_model(crane, name="crane")
            assert scene.model_animations("crane") == {"swing": 2.0}
            reach = []
            for seconds in (0, 0.5, 2, 2.5):
                scene.pose_model("crane", seconds)
                reach.append(scene.actor_of("crane").GetBounds()[1])
            assert reach == pytest.approx([0.5, 5.5, 10.5, 5.5])
            assert scene.actor_of("crane").GetBounds()[4] == pytest.approx(-5.5)

    def test_a_pose_and_a_place_go_together_and_are_kept(self, crane):
        """In a figure written down and drawn again."""
        shift = np.eye(4)
        shift[0, 3] = 100
        with Scene3D(off_screen=True) as scene:
            scene.import_model(crane, name="crane")
            scene.pose_model("crane", 1, animation="swing").place_model("crane", shift)
            assert scene.actor_of("crane").GetBounds()[1] == pytest.approx(110.5)
            written = scene.figure_spec.to_dict()
        with Scene3D.from_figure(FigureSpec.from_dict(written)) as again:
            assert again.actor_of("crane").GetBounds()[1] == pytest.approx(110.5)

    def test_what_is_refused(self, crane, tmp_path):
        """An animation the model does not have, and a model that has none."""
        import pyvista as pv

        still = tmp_path / "still.stl"
        pv.Cube().triangulate().save(still)
        with Scene3D(off_screen=True) as scene:
            scene.import_model(crane, name="crane")
            scene.import_model(str(still), name="still")
            assert scene.model_animations("still") == {}
            with pytest.raises(ValueError, match="it has \\['swing'\\]"):
                scene.pose_model("crane", 0, animation="walk")
            with pytest.raises(ValueError, match="no animations"):
                scene.pose_model("still", 0)


class TestAnimatedPage:
    """`export_html(frames=)`."""

    @staticmethod
    def _grow(scene, height):
        """Draw a frame: a relief of its own height."""
        if "relief" in scene.layer_ids:
            scene.remove_layer("relief")
        scene.terrain(
            np.outer(np.arange(4.0), np.ones(5)) * height,
            name="relief",
            show_scalar_bar=False,
        )

    def test_each_part_is_shown_on_its_own_frames(self, tmp_path):
        """A layer nobody changes on all of them, and one that is hidden on none."""
        with Scene3D(off_screen=True) as scene:
            scene.points(np.array([[1, 1]]), name="fixed")
            scene.points(np.array([[2, 2]]), name="hidden", visible=False)
            file = scene.export_html(
                tmp_path / "page.html",
                frames=[1, 2, 3],
                update=self._grow,
                fps=4,
                labels=["a", "b", "</b>"],
            )
            assert scene.layer_ids == ["fixed", "hidden", "relief"]
            assert not scene.actor_of("hidden").GetVisibility()
            assert len(scene.plotter.actors) == 3
        page = open(file, encoding="utf-8").read()
        shows = json.loads(re.search(r"shows = (\[.*?\]), labels", page).group(1))
        assert sorted(shows) == [[0], [0, 1, 2], [1], [2]]
        assert "wait = 250" in page
        assert page.count("</b>") == 0
        assert page.rstrip().endswith("</html>")

    def test_a_frame_that_only_hides_a_layer(self, tmp_path):
        """Nothing is drawn twice for it."""
        with Scene3D(off_screen=True) as scene:
            self._grow(scene, 2)
            file = scene.export_html(
                tmp_path / "page.html",
                frames=[True, False, True],
                update=lambda s, on: s.set_visible("relief", on),
            )
        page = open(file, encoding="utf-8").read()
        assert "shows = [[0, 2]], labels" in page
        assert '"3 of 3"' in page

    @pytest.mark.parametrize(
        "asked",
        [
            {"frames": [1]},
            {"update": print},
            {"frames": [], "update": print},
            {"frames": [1], "update": print, "fps": 0},
            {"frames": [1], "update": print, "labels": ["a", "b"]},
        ],
    )
    def test_what_is_refused(self, tmp_path, asked):
        """Before anything is written."""
        file = tmp_path / "page.html"
        with (
            Scene3D(off_screen=True) as scene,
            pytest.raises(ValueError, match="animated page"),
        ):
            scene.export_html(file, **asked)
        assert not file.exists()

    @staticmethod
    def _shows(file):
        """Return which frames each part of a page is shown on."""
        page = open(file, encoding="utf-8").read()
        return json.loads(re.search(r"shows = (\[.*?\]), labels", page).group(1))

    def test_a_model_that_is_posed_is_in_it(self, crane, tmp_path):
        """Its moving part once for each frame, and the part that stays once for all."""
        with Scene3D(off_screen=True) as scene:
            scene.import_model(crane, name="crane")
            before = scene.actor_of("crane").GetBounds()
            file = scene.export_html(
                tmp_path / "p.html",
                frames=[0, 1, 2],
                update=lambda s, seconds: s.pose_model("crane", seconds),
            )
            assert scene.actor_of("crane").GetVisibility()
            assert scene.actor_of("crane").GetBounds() != before
        assert sorted(self._shows(file)) == [[0], [0, 1, 2], [1], [2]]

    @pytest.mark.parametrize("how", ["exaggerated", "recoloured", "edited"])
    def test_a_layer_changed_in_place_is_shown_as_it_was(self, how, tmp_path):
        """On each frame, although it is one actor all along."""

        def _change(scene, step):
            if how == "exaggerated":
                scene.vertical_exaggeration = step
            elif how == "edited":
                scene.mesh_of("relief").points[:, 2] += 1
                scene.mesh_of("relief").Modified()
            else:
                scene.actor_of("relief").prop.opacity = step / 4

        with Scene3D(off_screen=True) as scene:
            self._grow(scene, 1)
            file = scene.export_html(
                tmp_path / "p.html", frames=[1, 2, 3], update=_change
            )
        assert sorted(self._shows(file)) == [[0], [1], [2]]

    def test_a_heavy_page_is_reported(self, tmp_path, monkeypatch, caplog):
        """With what would make it lighter."""
        monkeypatch.setattr(animated_page, "_HEAVY", 10)
        with caplog.at_level(logging.WARNING), Scene3D(off_screen=True) as scene:
            self._grow(scene, 1)
            scene.export_html(tmp_path / "p.html", frames=[1], update=self._grow)
        assert "coarser layer make a lighter page" in caplog.text


class TestMovingWhatCannotMove:
    """Refused before the layer changes."""

    def test_a_place_that_is_no_matrix(self, tmp_path):
        """Or is not finite."""
        pv.Sphere().save(tmp_path / "ball.stl")
        with Scene3D(off_screen=True) as scene:
            scene.import_model(tmp_path / "ball.stl", name="ball")
            turn = np.eye(3)
            with pytest.raises(ValueError, match="4 by 4 matrix"):
                scene.place_model("ball", turn)
            assert "transform" not in scene.get_layer("ball").symbology.props

    def test_a_model_that_is_not_there(self, tmp_path):
        """Named, rather than drawn as nothing."""
        with Scene3D(off_screen=True) as scene:
            with pytest.raises(FileNotFoundError, match="gone.glb"):
                scene.import_model(tmp_path / "gone.glb")
