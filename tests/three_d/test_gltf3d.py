"""Tests for the textured glTF / GLB import (``Scene3D.import_gltf``, CM-8).

Gated on the optional ``3d`` extra (pyvista). A semantic ``FeatureCollection`` carries no appearance, so a
*textured* city model reaches the desktop tier as its ``to_gltf(materials=True)`` export, imported through
VTK's glTF importer. These tests build a tiny coloured model with PyVista's own glTF *writer* — so there is no
committed binary fixture and no network — then import it back and pin that it is a first-class layer: it is in
``layer_ids``, its per-surface materials survive the import (where :func:`pyvista.read` would drop them), it
hides and removes by id, it redraws in a grid, and — because its source is the file path — it round-trips
through a scene bundle.
"""

import tempfile
from pathlib import Path

import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.three_d import Scene3D  # noqa: E402
from digitalearth.three_d.app.panels import grid  # noqa: E402
from digitalearth.three_d.builders.mesh import GltfAsset, _open_gltf  # noqa: E402

#: The two material colours the model is written with, rounded as VTK reads them back. Proving both survive the
#: import is what distinguishes :meth:`Plotter.import_gltf` (keeps materials) from :func:`pyvista.read` (drops
#: them).
_TAN = (0.82, 0.71, 0.55)
_FIREBRICK = (0.7, 0.13, 0.13)


@pytest.fixture(autouse=True)
def _force_off_screen():
    """Render headless for every test."""
    previous = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    try:
        yield
    finally:
        pv.OFF_SCREEN = previous


@pytest.fixture
def gltf_model(tmp_path: Path) -> str:
    """Write a two-surface coloured glTF model and return its path.

    Two boxes — a tan "ground" and a firebrick "roof" — exported through PyVista's glTF writer, the same
    export/import round trip a real ``pyramids-citymodels`` ``to_gltf(materials=True)`` would feed.

    Returns:
        The path to the ``.gltf`` file.
    """
    writer = pv.Plotter(off_screen=True)
    writer.add_mesh(pv.Box(bounds=(0, 1, 0, 1, 0, 1)).triangulate(), color="tan")
    writer.add_mesh(pv.Box(bounds=(0, 1, 0, 1, 1, 2)).triangulate(), color="firebrick")
    path = tmp_path / "city.gltf"
    writer.export_gltf(str(path))
    writer.close()
    return str(path)


def _part_colors(scene: Scene3D, layer_id: str) -> set:
    """Return the rounded material colour of every surface grouped under a ``gltf`` layer's assembly.

    Args:
        scene: The scene the layer was drawn into.
        layer_id: The ``gltf`` layer to read.

    Returns:
        A set of ``(r, g, b)`` colour triples, one per imported surface.
    """
    assembly = scene.renderer.drawn[layer_id][0]
    parts = assembly.GetParts()
    parts.InitTraversal()
    colors = set()
    for _ in range(parts.GetNumberOfItems()):
        prop = parts.GetNextProp3D()
        colors.add(
            tuple(round(channel, 2) for channel in prop.GetProperty().GetColor())
        )
    return colors


def test_the_gltf_scheme_resolves_to_the_path_it_names():
    """The ``gltf:`` resolver hands back the path, keeping a Windows drive letter past the first colon."""
    assert _open_gltf("gltf:C:/models/city.glb") == GltfAsset("C:/models/city.glb")


def test_import_gltf_registers_one_layer(gltf_model):
    """Importing a model records exactly one ``gltf`` layer and draws an actor for it."""
    scene = Scene3D(off_screen=True)
    actor = scene.import_gltf(gltf_model)
    assert actor is not None
    assert scene.layer_ids == ["gltf-1"]
    assert "gltf-1" in scene.renderer.drawn
    scene.close()


def test_import_gltf_keeps_each_surfaces_material(gltf_model):
    """Both surfaces' materials survive the import — the point of using the importer over ``pyvista.read``."""
    scene = Scene3D(off_screen=True)
    scene.import_gltf(gltf_model)
    assert _part_colors(scene, "gltf-1") == {_TAN, _FIREBRICK}
    scene.close()


def test_import_gltf_layer_hides_and_shows_by_id(gltf_model):
    """The grouped model toggles visibility as one unit through the layer's id."""
    scene = Scene3D(off_screen=True)
    scene.import_gltf(gltf_model)
    assert scene.renderer.is_visible("gltf-1") is True
    scene.set_visible("gltf-1", False)
    assert scene.renderer.is_visible("gltf-1") is False
    scene.set_visible("gltf-1", True)
    assert scene.renderer.is_visible("gltf-1") is True
    scene.close()


def test_import_gltf_layer_removes_by_id(gltf_model):
    """Removing the layer takes the whole model off the plotter, leaving no orphaned surface actor."""
    scene = Scene3D(off_screen=True)
    scene.import_gltf(gltf_model)
    scene.remove_layer("gltf-1")
    assert scene.layer_ids == []
    assert len(scene.plotter.renderer.actors) == 0
    scene.close()


def test_import_gltf_added_hidden_is_described_but_not_drawn(gltf_model):
    """``visible=False`` describes the layer and keeps its id without drawing it until it is shown."""
    scene = Scene3D(off_screen=True)
    scene.import_gltf(gltf_model, visible=False)
    assert scene.layer_ids == ["gltf-1"]
    assert scene.renderer.is_visible("gltf-1") is False
    scene.close()


def test_import_gltf_redraws_in_a_grid(gltf_model):
    """A grid replays the model from its path into its own cell — the FigureSpec is the source of truth."""
    scene = Scene3D(off_screen=True)
    scene.import_gltf(gltf_model)
    plotter = grid([scene], off_screen=True)
    # The model's surfaces were re-imported into the composed cell, not lost.
    assert len(plotter.renderer.actors) >= 1
    plotter.close()


def test_import_gltf_round_trips_through_a_bundle(gltf_model):
    """Because its source is the file path, the layer survives ``save_bundle`` / ``open_bundle``."""
    scene = Scene3D(off_screen=True)
    scene.import_gltf(gltf_model)
    bundle = Path(tempfile.mkdtemp()) / "scene.zip"
    scene.save_bundle(bundle)
    scene.close()

    reopened = Scene3D.open_bundle(bundle, off_screen=True)
    assert reopened.layer_ids == ["gltf-1"]
    assert _part_colors(reopened, "gltf-1") == {_TAN, _FIREBRICK}
    reopened.close()
