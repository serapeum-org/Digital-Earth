"""Warp a 3-D mesh surface by a scalar or vector field (GRP-2: PV5).

PyVista's ``warp_by_scalar`` / ``warp_by_vector`` do what ``relief=`` / ``node_z=`` cannot: ``warp_by=`` *adds*
``scalar x factor`` to the existing z (so it composes a second field on top of a base elevation, rather than
replacing z the way ``relief``/``node_z`` do), and ``warp_vector=`` displaces each node by a per-node 3-vector —
moving it in x and y, not only z. Both are per-node fields carried through the geometry's drop/re-index. Headless.
"""

# ruff: noqa: E402
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.three_d import Scene3D


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to draw warped meshes into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestWarpByScalar:
    """``warp_by=`` adds a scalar field to the surface's existing z."""

    def test_warp_by_adds_to_the_node_z_base(self, scene, ugrid_mesh):
        """``warp_by`` lifts each node by ``scalar x warp_factor`` on top of its ``node_z`` (PV5).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.

        Test scenario:
            A mesh laid at ``node_z=1`` everywhere, warped by a field that is ``4`` on the last node (factor 2),
            reaches z = 1 + 4*2 = 9 — the warp composed on top of the base, which ``node_z`` alone (max z 1)
            cannot do, since ``node_z`` replaces z rather than adding to it.
        """
        mesh = ugrid_mesh("node").mesh
        base = np.ones(len(mesh.node_x))
        field = np.array([0.0, 0.0, 0.0, 0.0, 4.0])
        scene.trimesh(mesh, node_z=base, warp_by=field, warp_factor=2.0, name="w")
        z = scene.layers[0][0].points[:, 2]
        assert float(z.max()) == pytest.approx(9.0), z.max()

    def test_node_z_alone_does_not_add(self, scene, ugrid_mesh):
        """Without ``warp_by`` the same ``node_z`` base stays flat at 1 — proving the warp did the lifting.

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        mesh = ugrid_mesh("node").mesh
        scene.trimesh(mesh, node_z=np.ones(len(mesh.node_x)), name="flat")
        z = scene.layers[0][0].points[:, 2]
        assert float(z.max()) == pytest.approx(1.0), z.max()

    def test_a_wrong_length_warp_by_is_refused(self, scene, ugrid_mesh):
        """A ``warp_by`` whose length is not the node count is refused, naming ``warp_by`` (PV5).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        mesh = ugrid_mesh("node").mesh
        wrong = np.ones(len(mesh.node_x) + 1)
        with pytest.raises(ValueError, match="warp_by"):
            scene.trimesh(mesh, warp_by=wrong)


class TestWarpByVector:
    """``warp_vector=`` displaces each node by a per-node 3-vector."""

    def test_warp_vector_moves_points_in_x(self, scene, ugrid_mesh):
        """A uniform ``+x`` vector shifts the whole surface in x — a move only a vector warp can make (PV5).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.

        Test scenario:
            The same mesh drawn plain, then with a per-node vector of ``[5, 0, 0]``: the warped surface's
            minimum x sits ~5 further along than the plain one, so the nodes moved horizontally — which
            ``relief``/``node_z`` (z-only) cannot do.
        """
        mesh = ugrid_mesh("node").mesh
        scene.trimesh(mesh, name="plain")
        plain_x = scene.layers[0][0].points[:, 0]
        vectors = np.tile(np.array([5.0, 0.0, 0.0]), (len(mesh.node_x), 1))
        scene.trimesh(mesh, warp_vector=vectors, name="warped")
        warped_x = scene.layers[1][0].points[:, 0]
        assert float(warped_x.min() - plain_x.min()) == pytest.approx(5.0), (
            plain_x.min(),
            warped_x.min(),
        )

    def test_a_wrong_shape_warp_vector_is_refused(self, scene, ugrid_mesh):
        """A ``warp_vector`` that is not ``(node_count, 3)`` is refused, naming ``warp_vector`` (PV5).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        mesh = ugrid_mesh("node").mesh
        wrong = np.ones((len(mesh.node_x), 2))
        with pytest.raises(ValueError, match="warp_vector"):
            scene.trimesh(mesh, warp_vector=wrong)
