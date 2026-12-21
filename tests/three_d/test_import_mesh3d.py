"""Single-mesh STL/PLY import via import_model (PX3).

`import_model` reads glTF/GLB/OBJ/VRML/3DS through VTK's scene importers; STL and PLY are single-mesh formats
with no scene graph, so they are read with `pyvista.read` and added as one mesh. Verified by importing tiny
files written to a temp dir, so no committed fixture or display is needed. Headless; needs the `3d` extra.
"""

import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.three_d import Scene3D


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to import a mesh into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


@pytest.mark.parametrize("suffix", [".stl", ".ply"])
def test_import_model_reads_a_single_mesh_file(scene, tmp_path, suffix):
    """A tiny STL/PLY file imports as one layer with the mesh's points (PX3).

    Args:
        scene: The scene under test.
        tmp_path: pytest temp dir for the written mesh file.
        suffix: The single-mesh format under test.
    """
    path = tmp_path / f"mesh{suffix}"
    pv.Sphere(theta_resolution=8, phi_resolution=8).save(str(path))
    actor = scene.import_model(str(path), name="m")
    assert actor is not None, "import_model returned None for a non-empty mesh"
    assert scene.renderer.drawn["m"][0].n_points > 0, scene.renderer.drawn["m"][
        0
    ].n_points


def test_an_empty_single_mesh_is_skipped(scene, tmp_path, monkeypatch):
    """A single-mesh file that reads to zero points is skipped (returns None) on a non-strict scene (PX3).

    Args:
        scene: The scene under test (default non-strict).
        tmp_path: pytest temp dir for the .ply path.
        monkeypatch: Replaces `pyvista.read` with one returning an empty mesh (VTK cannot write an empty PLY).
    """
    import pyvista

    path = tmp_path / "empty.ply"
    path.write_text("")
    monkeypatch.setattr(pyvista, "read", lambda _p: pyvista.PolyData())
    assert scene.import_model(str(path), name="m") is None
    assert "m" not in scene.renderer.drawn, list(scene.renderer.drawn)


def test_an_unsupported_suffix_is_still_refused(scene, tmp_path):
    """A suffix neither a scene importer nor a single-mesh reader handles is refused (PX3).

    Args:
        scene: The scene under test.
        tmp_path: pytest temp dir.
    """
    bad = tmp_path / "model.xyz"
    bad.write_text("not a model")
    bad_path = str(bad)
    with pytest.raises(ValueError, match="import_model"):
        scene.import_model(bad_path)
