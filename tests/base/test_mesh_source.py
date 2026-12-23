"""Tests for :class:`digitalearth.base.sources.mesh.MeshSource` — the unstructured-mesh value object.

The extraction that *builds* one from a pyramids ``MeshDataset`` is covered in ``test_sources.py``; this
file covers the container itself: what it validates, and what it hands back.
"""

import numpy as np
import pytest

from digitalearth.base.sources import MESH_LOCATIONS, DimensionInfo, MeshSource


def _axes(n: int = 4) -> tuple:
    """Build ``n`` node coordinates as the two axis dimensions a MeshSource takes.

    Args:
        n: How many nodes.

    Returns:
        tuple: the x and y :class:`DimensionInfo` pair.
    """
    return (
        DimensionInfo(np.linspace(0.0, 1.0, n), "x"),
        DimensionInfo(np.zeros(n), "y"),
    )


class TestMeshSource:
    """Tests for the MeshSource container."""

    def test_init_keeps_the_triangulation_and_the_location(self):
        """The triangles and the location are handed back exactly as given.

        Test scenario:
            A two-triangle mesh with one value per face. The container is a record, so it must not
            reorder, copy-and-alter or re-derive what it was given.
        """
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        x, y = _axes()
        src = MeshSource(
            DimensionInfo(np.array([10.0, 20.0]), "z"),
            x,
            y,
            triangles=faces,
            location="face",
            crs=4326,
            units="m",
        )
        assert src.triangles.tolist() == faces.tolist(), (
            f"triangles were altered: {src.triangles.tolist()}"
        )
        assert src.location == "face", f"expected 'face', got {src.location!r}"
        assert src.n_triangles == 2, f"expected 2 triangles, got {src.n_triangles}"
        assert src.units == "m", f"units not carried: {src.units!r}"
        assert src.crs == 4326, f"crs not carried: {src.crs!r}"

    @pytest.mark.parametrize("location", list(MESH_LOCATIONS))
    def test_init_accepts_every_declared_location(self, location):
        """Each location the module declares is accepted.

        Args:
            location: One of :data:`MESH_LOCATIONS`.

        Test scenario:
            Guards the pair: a location added to the tuple but rejected by the constructor — or the
            reverse — is a contradiction this catches.
        """
        x, y = _axes(3)
        src = MeshSource(None, x, y, triangles=np.array([[0, 1, 2]]), location=location)
        assert src.location == location

    @pytest.mark.parametrize("location", ["edge", "volume", "", "FACE", None])
    def test_init_refuses_a_location_no_surface_render_can_colour(self, location):
        """A location outside the declared pair is refused, rather than guessed at by a renderer.

        Args:
            location: A location a 2-D surface render cannot colour.

        Test scenario:
            CF-UGRID names more locations than a surface can shade. Accepting one would leave a renderer
            to pick which array to colour, which is exactly the guess this refusal prevents. ``"FACE"``
            is included because the comparison is deliberately case-sensitive.
        """
        x, y = _axes(3)
        triangles = np.array([[0, 1, 2]])
        with pytest.raises(ValueError, match="is not one of"):
            MeshSource(None, x, y, triangles=triangles, location=location)

    def test_n_triangles_is_zero_when_there_is_no_triangulation(self):
        """An empty or non-2-D triangulation reports no triangles instead of raising on ``.shape[0]``.

        Test scenario:
            ``n_triangles`` is read for messages (an off-limb refusal names the count), so it has to
            answer for a degenerate mesh rather than raise while a refusal is being worded.
        """
        x, y = _axes(3)
        src = MeshSource(None, x, y, triangles=np.array([]), location="node")
        assert src.n_triangles == 0, f"expected 0, got {src.n_triangles}"

    def test_triangles_are_an_array_even_when_handed_a_list(self):
        """A nested list is normalised to an array, so a drawer can index it without converting first."""
        x, y = _axes(3)
        src = MeshSource(None, x, y, triangles=[[0, 1, 2]], location="node")
        assert isinstance(src.triangles, np.ndarray), (
            f"expected an ndarray, got {type(src.triangles).__name__}"
        )
        assert src.n_triangles == 1

    def test_it_is_a_source_so_the_shared_readers_still_work(self):
        """A MeshSource answers the Source contract — the axes, the CRS and the metadata fallback.

        Test scenario:
            Everything that already reads a ``Source`` (the style matcher, the field-name lookup) is
            handed these too, so the inherited half has to keep working rather than being shadowed.
        """
        x, y = _axes(3)
        src = MeshSource(
            DimensionInfo(np.arange(3.0), "z"),
            x,
            y,
            triangles=np.array([[0, 1, 2]]),
            location="node",
            metadata={"kind": "mesh"},
        )
        assert src.metadata("kind") == "mesh"
        assert src.metadata("variable", "FALLBACK") == "FALLBACK"
        assert src.x.values.size == 3
        assert src.y.values.size == 3
        assert src.crs is None
        assert src.epsg is None

    def test_init_refuses_a_triangulation_that_is_not_three_columns(self):
        """A triangulation that is not ``(n_triangles, 3)`` is refused (review L4)."""
        x, y = _axes(4)
        quads = np.array([[0, 1, 2, 3]])
        with pytest.raises(ValueError, match=r"\(n_triangles, 3\)"):
            MeshSource(None, x, y, triangles=quads, location="node")

    def test_init_refuses_triangles_indexing_a_node_that_is_not_there(self):
        """A node index beyond the coordinates is refused, rather than failing inside matplotlib."""
        x, y = _axes(3)
        beyond = np.array([[0, 1, 99]])
        with pytest.raises(ValueError, match="index nodes outside"):
            MeshSource(None, x, y, triangles=beyond, location="node")

    @pytest.mark.parametrize(
        "location, size, expected_word",
        [("face", 9, "triangle"), ("node", 2, "node")],
    )
    def test_init_refuses_values_that_do_not_match_the_location(
        self, location, size, expected_word
    ):
        """``z`` must hold one value per node or per triangle, as ``location`` says (review L4).

        Args:
            location: Where the values claim to sit.
            size: How many values are supplied, deliberately wrong for that location.
            expected_word: The unit the message should name.

        Test scenario:
            This is the gap H4 was firing through: a temporal variable built a Source whose ``z`` was the
            wrong length for its location, and the complaint arrived as an IndexError from matplotlib.
        """
        x, y = _axes(4)
        values = DimensionInfo(np.arange(float(size)), "z")
        triangles = np.array([[0, 1, 2]])
        with pytest.raises(ValueError, match=f"one per {expected_word}"):
            MeshSource(values, x, y, triangles=triangles, location=location)

    def test_init_refuses_a_float_triangulation(self):
        """A float triangulation is refused: it indexes nothing (round-2 L1)."""
        x, y = _axes(3)
        floats = np.array([[0.0, 1.0, 2.0]])
        with pytest.raises(ValueError, match="integer node indices"):
            MeshSource(None, x, y, triangles=floats, location="node")


class TestTheMeshIsPlaced:
    """`to_crs` moves the nodes and keeps the values on their own triangles."""

    def _mesh(self, x, location="face", values=(1.0, 2.0), crs=4326):
        """Return two triangles over four nodes, the second one using the last node."""
        return MeshSource(
            DimensionInfo(np.array(values), "depth", "m"),
            DimensionInfo(np.array(x, dtype=float), "x"),
            DimensionInfo(np.array([0.0, 0.0, 1.0, 1.0]), "y"),
            triangles=np.array([[0, 1, 2], [1, 3, 2]]),
            location=location,
            crs=crs,
            metadata={"variable": "depth"},
            units="m",
        )

    def test_the_nodes_move_and_the_rest_travels(self):
        """The CRS, the name and the units come along."""
        moved = self._mesh([0, 1, 0, 1]).to_crs(3857)
        assert moved.x.values[1] == pytest.approx(111319.49, abs=0.01)
        assert (moved.crs, moved.units, moved.z.units) == (3857, "m", "m")
        assert moved.metadata("variable") == "depth"

    @pytest.mark.parametrize("crs, target", [(None, 3857), (3857, "EPSG:3857")])
    def test_a_mesh_already_there_is_handed_back(self, crs, target):
        """So is one that declares no CRS, which nothing can move."""
        mesh = self._mesh([0, 1, 0, 1], crs=crs)
        assert mesh.to_crs(target) is mesh

    @pytest.mark.parametrize(
        "location, values, kept",
        [("face", (1.0, 2.0), [1.0]), ("node", (1.0, 2.0, 3.0, 9.0), [1.0, 2.0, 3.0])],
    )
    def test_a_triangle_with_an_unplaced_node_goes(self, location, values, kept):
        """With its node and its value, and the nodes left are renumbered."""
        moved = self._mesh([0, 1, 0, np.inf], location, values).to_crs(3857)
        assert moved.triangles.tolist() == [[0, 1, 2]]
        assert moved.z.values.tolist() == kept
        assert np.isfinite(moved.x.values).all()

    def test_a_mesh_placed_nowhere_says_so(self):
        """The error every tier reads as a layer to skip."""
        from digitalearth.base.crs import OffLimbError

        mesh = self._mesh([np.inf] * 4)
        with pytest.raises(OffLimbError, match="none of the mesh"):
            mesh.to_crs(3857)

    def test_a_geometry_alone_is_moved_too(self):
        """Values are optional."""
        x, y = _axes(3)
        mesh = MeshSource(
            None, x, y, triangles=np.array([[0, 1, 2]]), location="node", crs=4326
        )
        assert mesh.to_crs(3857).z is None
        assert mesh.triangle_values is None

    def test_an_empty_mesh_has_no_triangle_values(self):
        """Whatever sits on its nodes."""
        x, y = _axes(3)
        z = DimensionInfo(np.arange(3.0), "z")
        mesh = MeshSource(z, x, y, triangles=np.array([]), location="node", crs=4326)
        assert mesh.triangle_values.size == 0
        assert mesh.to_crs(3857) is mesh
