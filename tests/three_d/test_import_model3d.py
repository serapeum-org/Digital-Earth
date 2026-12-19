"""Import OBJ / VRML / 3DS models on the 3-D tier (GRP-2: PV4).

`Scene3D.import_model(path)` generalises the glTF import path to any model format VTK's importers read, chosen by
the file suffix — ``.gltf``/``.glb`` keep their PBR materials, ``.obj``/``.wrl``/``.3ds`` import geometry. The
model is a path-sourced layer like the glTF one (hideable, bundle-round-tripping). All headless.
"""

import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.three_d import Scene3D  # noqa: E402


def _obj_file(tmp_path) -> str:
    """Write a minimal one-triangle OBJ model and return its path.

    Args:
        tmp_path: The pytest temporary directory.

    Returns:
        The path to the written ``.obj`` file.
    """
    path = tmp_path / "tri.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    return str(path)


def _vrml_file(tmp_path) -> str:
    """Write a minimal VRML (``.wrl``) model with one indexed face and return its path.

    Args:
        tmp_path: The pytest temporary directory.

    Returns:
        The path to the written ``.wrl`` file.
    """
    path = tmp_path / "tri.wrl"
    path.write_text(
        "#VRML V2.0 utf8\n"
        "Shape {\n"
        "  geometry IndexedFaceSet {\n"
        "    coord Coordinate { point [ 0 0 0, 1 0 0, 0 1 0 ] }\n"
        "    coordIndex [ 0, 1, 2, -1 ]\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    return str(path)


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to import models into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestImportModel:
    """`Scene3D.import_model` imports a model file by suffix as one layer."""

    def test_an_obj_model_is_imported_as_a_layer(self, scene, tmp_path):
        """An OBJ model adds one layer and returns its actor.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.
        """
        before = len(scene.layer_ids)
        actor = scene.import_model(_obj_file(tmp_path))
        assert actor is not None, "import_model(.obj) drew nothing"
        assert len(scene.layer_ids) == before + 1, "import_model(.obj) added no layer"

    def test_a_vrml_model_is_imported_as_a_layer(self, scene, tmp_path):
        """A VRML (.wrl) model adds one layer.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.
        """
        before = len(scene.layer_ids)
        scene.import_model(_vrml_file(tmp_path))
        assert len(scene.layer_ids) == before + 1, "import_model(.wrl) added no layer"

    def test_the_3ds_suffix_dispatches_to_import_3ds(
        self, scene, tmp_path, monkeypatch
    ):
        """A ``.3ds`` path routes to the plotter's ``import_3ds`` importer.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.
            monkeypatch: pytest's monkeypatch fixture.

        Test scenario:
            3DS is binary, so rather than ship a binary fixture this asserts the suffix dispatch reaches
            ``import_3ds`` — the branch that is otherwise untested — by recording the importer it calls.
        """
        path = tmp_path / "m.3ds"
        path.write_bytes(b"")
        called = {}
        real = scene.plotter.import_3ds

        def _spy(p, *a, **k):
            called["path"] = p
            return real(p, *a, **k) if False else None

        monkeypatch.setattr(scene.plotter, "import_3ds", _spy)
        scene.import_model(str(path))
        assert called.get("path") == str(path), "a .3ds path did not reach import_3ds"

    def test_an_unknown_suffix_is_refused(self, scene, tmp_path):
        """A suffix no importer handles is refused with a clear error.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.
        """
        path = tmp_path / "m.xyz"
        path.write_text("nope", encoding="utf-8")
        unsupported = str(path)
        with pytest.raises(ValueError, match="import_model"):
            scene.import_model(unsupported)
