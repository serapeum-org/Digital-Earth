"""Silhouette outlines on a 3-D layer (GRP-2: PV3).

Passing ``outline=True`` to any layer builder draws a PyVista silhouette (``Plotter.add_silhouette``) around the
layer's mesh — the 3-D counterpart of a polygon stroke. The outline keyword rides through the builders' ``**kwargs``
(so no builder signature changes), is stripped before ``add_mesh`` so it never reaches it, is recorded on the
layer's description (so it round-trips), and its actor is held in a side-registry so it hides and removes with the
layer. Headless; needs the ``3d`` extra.
"""

# ruff: noqa: E402
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.three_d import Scene3D
from digitalearth.three_d.render.renderer import _is_visible


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to draw outlined layers into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestOutline:
    """``outline=`` draws a silhouette that is recorded on, and tied to, the layer."""

    def test_outline_adds_a_silhouette_recorded_on_the_layer(self, scene, ugrid_mesh):
        """``outline=True`` registers a silhouette actor and records the keyword on the layer (PV3).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.

        Test scenario:
            A mesh drawn with ``outline=True`` gains a silhouette in the renderer's side-registry, and its
            description carries ``outline`` — so a bundle/grid reload redraws it from the description.
        """
        scene.trimesh(ugrid_mesh("node").mesh, name="m", outline=True)
        assert "m" in scene.renderer.silhouettes, list(scene.renderer.silhouettes)
        assert scene.get_layer("m").symbology.props.get("outline") is True

    def test_a_layer_without_outline_has_no_silhouette(self, scene, ugrid_mesh):
        """A layer drawn without ``outline`` registers no silhouette (PV3).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        scene.trimesh(ugrid_mesh("node").mesh, name="m")
        assert "m" not in scene.renderer.silhouettes, list(scene.renderer.silhouettes)

    def test_the_silhouette_hides_and_shows_with_the_layer(self, scene, ugrid_mesh):
        """Toggling the layer's visibility toggles its silhouette too (PV3).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        scene.trimesh(ugrid_mesh("node").mesh, name="m", outline=True)
        sil = scene.renderer.silhouettes["m"]
        scene.set_visible("m", False)
        hidden = _is_visible(sil)
        scene.set_visible("m", True)
        assert (hidden, _is_visible(sil)) == (False, True), (
            hidden,
            _is_visible(sil),
        )

    def test_the_silhouette_is_removed_with_the_layer(self, scene, ugrid_mesh):
        """Removing the layer removes its silhouette from the registry (PV3).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        scene.trimesh(ugrid_mesh("node").mesh, name="m", outline=True)
        scene.remove_layer("m")
        assert "m" not in scene.renderer.silhouettes, list(scene.renderer.silhouettes)

    def test_an_outline_on_a_layer_drawn_hidden_is_hidden_too(self, scene, ugrid_mesh):
        """A layer added with ``visible=False`` draws its silhouette hidden, not stranded visible (PV3).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.

        Test scenario:
            ``trimesh(..., outline=True, visible=False)`` still registers the silhouette (so a later
            ``set_visible(True)`` reveals it) but draws it hidden, matching the layer's main actor.
        """
        scene.trimesh(ugrid_mesh("node").mesh, name="m", outline=True, visible=False)
        sil = scene.renderer.silhouettes["m"]
        assert not _is_visible(sil), "a hidden layer's outline should be drawn hidden"

    def test_outline_color_and_width_do_not_reach_add_mesh(self, scene, ugrid_mesh):
        """``outline_color`` / ``outline_width`` are consumed for the silhouette, not forwarded to add_mesh (PV3).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.

        Test scenario:
            A mesh with ``outline=True, outline_color="red", outline_width=3`` draws without an
            ``add_mesh`` keyword error (the outline keywords are stripped) and still records a silhouette.
        """
        scene.trimesh(
            ugrid_mesh("node").mesh,
            name="m",
            outline=True,
            outline_color="red",
            outline_width=3.0,
        )
        assert "m" in scene.renderer.silhouettes, list(scene.renderer.silhouettes)
